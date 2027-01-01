// Reference outputs of llama.cpp's PEG chat builders, for LlamaFFM's Java port
#include "chat-peg-parser.h"
#include "json-schema-to-grammar.h"
#include "chat.h"
#include <fstream>
#include <iostream>
#include <sstream>

using json = common_json;

static common_peg_arena build_case(const json & c) {
    common_chat_peg_builder p;
    auto tools = c.at("tools");
    std::string kind = c.at("kind");
    bool parallel = c.value("parallel", false);
    bool force = c.value("force", false);
    common_peg_parser calls = p.eps();
    std::string start;
    if (kind == "json") {
        start = c.value("start", "<tool_call>");
        common_chat_tool_choice choice;
        if (c.contains("allowed")) for (auto & a : c["allowed"]) choice.allowed.push_back(a);
        std::vector<std::string> order;
        if (c.contains("order")) for (auto & a : c["order"]) order.push_back(a);
        calls = p.standard_json_tools(start, c.value("end", "</tool_call>"), tools, parallel, force,
            c.value("name_key", ""), c.value("args_key", ""), c.value("array", false), c.value("function_is_key", false),
            c.value("id_key", ""), c.value("gen_id_key", ""), order, c.value("openai", false), choice);
    } else if (kind == "constructed") {
        std::map<std::string, std::string> markers;
        if (c.contains("markers")) for (const auto & kv : c["markers"].items()) markers[kv.key()] = kv.value().get<std::string>();
        start = markers.count("tool_call_start_marker") ? markers["tool_call_start_marker"] : "<tool_call>";
        calls = p.standard_constructed_tools(markers, tools, parallel, force);
    } else {
        start = "[";
        calls = p.python_style_tool_calls(tools, parallel, c.value("json_literals", false), c.value("undeclared", false));
        if (!force) calls = p.optional(calls);
    }
    auto reasoning = p.optional(p.literal("<think>") + p.reasoning(p.until("</think>")) + p.literal("</think>") + p.space());
    auto root = reasoning + p.content(p.until(start)) + calls + p.space() + p.end();
    p.set_root(root);
    return p.build();
}

int main(int argc, char ** argv) {
    std::ifstream in(argv[1]); std::stringstream ss; ss << in.rdbuf();
    json cases = json::parse(ss.str());
    json out = json::array();
    for (auto & c : cases) {
        json r;
        try {
            auto arena = build_case(c);
            r["grammar"] = build_grammar([&](const common_grammar_builder & b) { arena.build_grammar(b, false); });
            r["lazy"] = build_grammar([&](const common_grammar_builder & b) { arena.build_grammar(b, true); });
            json parses = json::array();
            for (auto & t : c.at("texts")) {
                std::string text = t;
                for (size_t n = 0; n <= text.size(); n++) {
                    bool partial = n < text.size();
                    std::string input = text.substr(0, n);
                    common_peg_parse_flags flags = COMMON_PEG_PARSE_FLAG_LENIENT;
                    if (!partial) flags |= COMMON_PEG_PARSE_FLAG_COMPLETE;
                    common_peg_parse_context ctx(input, flags);
                    json e;
                    try {
                        auto res = arena.parse(ctx);
                        e["type"] = common_peg_parse_result_type_name(res.type);
                        e["end"] = res.end;
                        common_chat_msg msg;
                        common_chat_peg_mapper mapper(msg);
                        mapper.from_ast(ctx.ast, res);
                        e["content"] = msg.content;
                        e["reasoning"] = msg.reasoning_content;
                        json calls = json::array();
                        for (auto & tc : msg.tool_calls) { json a = json::array(); a.push_back(tc.name); a.push_back(tc.arguments); a.push_back(tc.id); calls.push_back(a); }
                        e["calls"] = calls;
                    } catch (const std::exception & ex) {
                        e["error"] = ex.what();
                    }
                    parses.push_back(e);
                }
            }
            r["parses"] = parses;
        } catch (const std::exception & ex) {
            r["error"] = ex.what();
        }
        out.push_back(r);
    }
    std::cout << out.dump(1) << "\n";
}
