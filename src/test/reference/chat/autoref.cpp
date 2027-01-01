// Reference outputs of llama.cpp's chat autoparser, for LlamaFFM's Java port
#include "chat.h"
#include "chat-auto-parser.h"
#include "json.h"
#include <fstream>
#include <sstream>
#include <iostream>
using json = common_json;

static std::string mode_str(int m) { return std::to_string(m); }

static json analysis_json(const autoparser::autoparser & a) {
    json o = json::object();
    o["user_start"] = a.user_start;
    o["assistant_start"] = a.assistant_start;
    o["reasoning_mode"] = (int) a.reasoning.mode;
    o["reasoning_start"] = a.reasoning.start;
    o["reasoning_end"] = a.reasoning.end;
    o["content_mode"] = (int) a.content.mode;
    o["content_start"] = a.content.start;
    o["content_end"] = a.content.end;
    const auto & f = a.tools.format;
    o["tool_mode"] = (int) f.mode;
    o["section_start"] = f.section_start;
    o["section_end"] = f.section_end;
    o["per_call_start"] = f.per_call_start;
    o["per_call_end"] = f.per_call_end;
    o["fun_name_is_key"] = f.fun_name_is_key;
    o["tools_array_wrapped"] = f.tools_array_wrapped;
    o["openai_wrapper_trigger"] = f.openai_wrapper_trigger;
    o["function_field"] = f.function_field;
    o["name_field"] = f.name_field;
    o["args_field"] = f.args_field;
    o["id_field"] = f.id_field;
    o["gen_id_field"] = f.gen_id_field;
    json order = json::array();
    for (auto & s : f.parameter_order) order.push_back(s);
    o["parameter_order"] = order;
    o["name_prefix"] = a.tools.function.name_prefix;
    o["name_suffix"] = a.tools.function.name_suffix;
    o["args_separator"] = a.tools.function.args_separator;
    o["close"] = a.tools.function.close;
    const auto & g = a.tools.arguments;
    o["args_start"] = g.start;
    o["args_end"] = g.end;
    o["arg_name_prefix"] = g.name_prefix;
    o["arg_name_suffix"] = g.name_suffix;
    o["arg_value_prefix"] = g.value_prefix;
    o["arg_value_suffix"] = g.value_suffix;
    o["arg_separator"] = g.separator;
    o["tolerate_intertag_whitespace"] = g.tolerate_intertag_whitespace;
    o["call_id_pos"] = (int) a.tools.call_id.pos;
    o["call_id_prefix"] = a.tools.call_id.prefix;
    o["call_id_suffix"] = a.tools.call_id.suffix;
    json pt = json::array();
    for (auto & s : a.preserved_tokens) pt.push_back(s);
    o["preserved_tokens"] = pt;
    json st = json::array();
    for (auto & s : a.additional_stops) st.push_back(s);
    o["additional_stops"] = st;
    return o;
}

static json msg_json(const common_chat_msg & m) {
    json o = json::array();
    o.push_back(m.content);
    o.push_back(m.reasoning_content);
    json calls = json::array();
    for (auto & c : m.tool_calls) {
        json cj = json::array();
        cj.push_back(c.name);
        cj.push_back(c.arguments);
        cj.push_back(c.id);
        calls.push_back(cj);
    }
    o.push_back(calls);
    return o;
}

static common_chat_templates_inputs inputs_of(const json & s) {
    common_chat_templates_inputs in;
    in.messages = common_chat_msgs_parse_oaicompat(s.at("messages"));
    if (s.contains("tools")) in.tools = common_chat_tools_parse_oaicompat(s.at("tools"));
    if (s.contains("tool_choice")) in.tool_choice = common_chat_tool_choice_parse_oaicompat(s.at("tool_choice"), in.tools);
    if (s.contains("parallel_tool_calls")) in.parallel_tool_calls = s.at("parallel_tool_calls").get<bool>();
    if (s.contains("json_schema")) in.json_schema = s.at("json_schema").dump();
    if (s.contains("enable_thinking")) in.enable_thinking = s.at("enable_thinking").get<bool>();
    if (s.contains("continuation")) in.continue_final_message = (common_chat_continuation) s.at("continuation").get<int>();
    in.add_generation_prompt = s.value("add_generation_prompt", true);
    in.reasoning_format = s.value("extract_reasoning", true) ? COMMON_REASONING_FORMAT_AUTO : COMMON_REASONING_FORMAT_NONE;
    in.now = std::chrono::system_clock::from_time_t(1798761600); // 2027-01-01
    return in;
}

static bool is_continuation(unsigned char c) { return (c & 0xC0) == 0x80; }

int main(int argc, char ** argv) {
    std::ifstream tf(argv[1]); std::stringstream ts; ts << tf.rdbuf(); std::string src = ts.str();
    std::ifstream sf(argv[2]); std::stringstream ss; ss << sf.rdbuf(); json scen = json::parse(ss.str());
    json out = json::object();
    try {
        common_chat_template tmpl(src, "<s>", "</s>");
        if (tmpl.dialect) out["dialect"] = tmpl.dialect->name() ? tmpl.dialect->name() : "?";
        else if (tmpl.analysis) out["analysis"] = analysis_json(*tmpl.analysis);
        else out["analysis_error"] = tmpl.analysis_error;
    } catch (const std::exception & e) {
        out["init_error"] = e.what();
        std::ofstream(argv[3]) << out.dump();
        return 0;
    }
    common_chat_templates_ptr t = common_chat_templates_init(nullptr, src, "<s>", "</s>");
    json results = json::array();
    for (auto & s : scen.at("scenarios")) {
        json o = json::object();
        try {
            auto in = inputs_of(s);
            auto p = common_chat_templates_apply(t.get(), in);
            o["prompt"] = p.prompt.str();
            json parts = json::array();
            for (auto & part : p.prompt.parts) { json q = json::array(); q.push_back(part.text); q.push_back((int) part.mark); parts.push_back(q); }
            o["parts"] = parts;
            o["gen"] = p.generation_prompt;
            o["grammar"] = p.grammar;
            o["lazy"] = p.grammar_lazy;
            json trig = json::array();
            for (auto & tr : p.grammar_triggers) { json q = json::array(); q.push_back((int) tr.type); q.push_back(tr.value); trig.push_back(q); }
            o["triggers"] = trig;
            json pt = json::array();
            for (auto & x : p.preserved_tokens) pt.push_back(x);
            o["preserved"] = pt;
            json st = json::array();
            for (auto & x : p.additional_stops) st.push_back(x);
            o["stops"] = st;
            o["thinking_start"] = p.thinking_start_tag;
            json te = json::array();
            for (auto & x : p.thinking_end_tags) te.push_back(x);
            o["thinking_ends"] = te;

            // answers in the template's own format: what it renders for an assistant message after the prompt
            json parses = json::array();
            for (auto & answer : s.value("answers", json::array())) {
                json po = json::object();
                std::string output;
                if (answer.is_string()) {
                    output = answer.get<std::string>();
                } else {
                    auto full_in = inputs_of(s);
                    full_in.add_generation_prompt = false;
                    auto msgs = s.at("messages");
                    msgs.push_back(answer);
                    full_in.messages = common_chat_msgs_parse_oaicompat(msgs);
                    full_in.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
                    full_in.json_schema.clear();
                    std::string full;
                    try { full = common_chat_templates_apply(t.get(), full_in).prompt.str(); } catch (const std::exception & e) { po["render_error"] = e.what(); parses.push_back(po); continue; }
                    std::string base = p.prompt.str();
                    if (full.compare(0, base.size(), base) != 0) { po["no_prefix"] = true; parses.push_back(po); continue; }
                    output = full.substr(base.size());
                }
                po["output"] = output;
                common_chat_parser_params pp(p);
                pp.parser = p.parser;
                json steps = json::array();
                std::string last;
                for (size_t n = 0; n <= output.size(); n++) {
                    if (n < output.size() && is_continuation((unsigned char) output[n])) continue;
                    bool partial = n < output.size();
                    json r;
                    try { r = msg_json(common_chat_parse(common_chat_input(output.substr(0, n)), partial, pp)); }
                    catch (const std::exception & e) { r = json(std::string("ERR")); }
                    std::string d = r.dump();
                    if (d != last) { json q = json::array(); q.push_back((int) n); q.push_back(r); steps.push_back(q); last = d; }
                }
                // the complete answer, also when it is a prefix of itself
                json fin;
                try { fin = msg_json(common_chat_parse(common_chat_input(output), false, pp)); } catch (const std::exception & e) { fin = json(std::string("ERR")); }
                po["final"] = fin;
                po["steps"] = steps;
                parses.push_back(po);
            }
            o["parses"] = parses;
        } catch (const std::exception & e) { o["err"] = std::string(e.what()); }
        results.push_back(o);
    }
    out["results"] = results;
    std::ofstream(argv[3]) << out.dump();
}
