// Reference outputs of llama.cpp's PEG parser for parsers described in a small JSON language, for LlamaFFM's port
#include "chat-peg-parser.h"
#include "json-schema-to-grammar.h"
#include "chat.h"
#include <fstream>
#include <iostream>
#include <sstream>

using json = common_json;

struct interp {
    common_chat_peg_builder & p;
    std::vector<common_peg_parser> build_all(const json & a, size_t from) {
        std::vector<common_peg_parser> out;
        for (size_t i = from; i < a.size(); i++) out.push_back(build(a[i]));
        return out;
    }
    std::vector<std::string> strings(const json & a) {
        std::vector<std::string> out;
        for (size_t i = 0; i < a.size(); i++) out.push_back(a[i].get<std::string>());
        return out;
    }
    common_peg_parser build(const json & e) {
        std::string op = e[0].get<std::string>();
        auto s = [&](int i) { return e[i].get<std::string>(); };
        auto n = [&](int i) { return e[i].get<int>(); };
        auto b = [&](int i) { return build(e[i]); };
        if (op == "eps") return p.eps();
        if (op == "start") return p.start();
        if (op == "end") return p.end();
        if (op == "lit") return p.literal(s(1));
        if (op == "tok") return p.token(s(1));
        if (op == "toks") return p.token(strings(e[1]), e[2].get<bool>());
        if (op == "seq") { auto v = build_all(e, 1); return p.sequence(v); }
        if (op == "choice") { auto v = build_all(e, 1); return p.choice(v); }
        if (op == "rep") { auto c = b(1); return p.repeat(c, n(2), n(3)); }
        if (op == "opt") { auto c = b(1); return p.optional(c); }
        if (op == "star") { auto c = b(1); return p.zero_or_more(c); }
        if (op == "plus1") { auto c = b(1); return p.one_or_more(c); }
        if (op == "peek") { auto c = b(1); return p.peek(c); }
        if (op == "not") { auto c = b(1); return p.negate(c); }
        if (op == "any") return p.any();
        if (op == "space") return p.space();
        if (op == "chars") return p.chars(s(1), n(2), n(3));
        if (op == "str") return p.string_content(s(1)[0]);
        if (op == "until") return p.until(s(1));
        if (op == "until_one_of") return p.until_one_of(strings(e[1]));
        if (op == "until_p") { auto c = b(1); return p.until(c); }
        if (op == "rest") return p.rest();
        if (op == "through") {
            auto content = b(1);
            std::vector<common_peg_until_branch> branches;
            for (size_t i = 0; i < e[2].size(); i++) {
                auto d = build(e[2][i][0]);
                common_peg_until_branch br{d.id()};
                if (!e[2][i][1].is_null()) br.rest = build(e[2][i][1]).id();
                branches.push_back(br);
            }
            return p.through(content, branches, e[3].get<bool>());
        }
        if (op == "rule") { auto c = b(2); return p.rule(s(1), c, e.size() > 3 && e[3].get<bool>()); }
        if (op == "rule_fn") { json body = e[2]; return p.rule(s(1), [this, body]() { return build(body); }, e.size() > 3 && e[3].get<bool>()); }
        if (op == "ref") return p.ref(s(1));
        if (op == "trigger") { auto st = b(2); auto r = b(3); return p.trigger_rule(s(1), st, r); }
        if (op == "atomic") { auto c = b(1); return p.atomic(c); }
        if (op == "tag") { auto c = b(2); return p.tag(s(1), c); }
        if (op == "gbnf") { auto c = b(1); return p.gbnf(c, s(2)); }
        if (op == "schema") { auto c = b(1); return p.schema(c, s(2), e[3], e[4].get<bool>()); }
        if (op == "json") return p.json();
        if (op == "python_value") return p.python_value();
        if (op == "marker") return p.marker();
        if (op == "quoted") return p.quoted_string();
        if (op == "json_member") { auto c = b(2); return p.json_member(s(1), c); }
        if (op == "safe") { auto c = b(3); return p.tag_with_safe_content(s(1), s(2), c); }
        if (op == "permute") { auto v = build_all(e[2], 0); return p.permute(s(1), v); }
        if (op == "prefix") return p.prefix(s(1), s(2));
        if (op == "optspace") return p.optspace(s(1));
        if (op == "reasoning") { auto c = b(1); return p.reasoning(c); }
        if (op == "content") { auto c = b(1); return p.content(c); }
        if (op == "tool") { auto c = b(1); return p.tool(c); }
        if (op == "tool_open") { auto c = b(1); return p.tool_open(c); }
        if (op == "tool_close") { auto c = b(1); return p.tool_close(c); }
        if (op == "tool_id") { auto c = b(1); return p.tool_id(c); }
        if (op == "tool_name") { auto c = b(1); return p.tool_name(c); }
        if (op == "tool_args") { auto c = b(1); return p.tool_args(c); }
        if (op == "tool_arg") { auto c = b(1); return p.tool_arg(c); }
        if (op == "tool_arg_open") { auto c = b(1); return p.tool_arg_open(c); }
        if (op == "tool_arg_close") { auto c = b(1); return p.tool_arg_close(c); }
        if (op == "tool_arg_name") { auto c = b(1); return p.tool_arg_name(c); }
        if (op == "tool_arg_value") { auto c = b(1); return p.tool_arg_value(c); }
        if (op == "tool_arg_string_value") { auto c = b(1); return p.tool_arg_string_value(c); }
        throw std::runtime_error("unknown op " + op);
    }
};

int main(int argc, char ** argv) {
    std::ifstream in(argv[1]); std::stringstream ss; ss << in.rdbuf();
    json cases = json::parse(ss.str());
    json out = json::array();
    for (auto & c : cases) {
        json r = json::object();
        try {
            common_peg_tokens tokens;
            if (c.contains("tokens")) {
                for (const auto & kv : c["tokens"].items()) {
                    llama_token id = kv.value().get<int>();
                    tokens.ids.emplace(kv.key(), id);
                    tokens.tokens.emplace(id, common_peg_token{kv.key(), LLAMA_TOKEN_ATTR_CONTROL});
                }
            }
            common_chat_peg_builder p(tokens);
            interp I{p};
            p.set_root(I.build(c.at("parser")));
            auto arena = p.build();
            try { r["grammar"] = build_grammar([&](const common_grammar_builder & b) { arena.build_grammar(b, false); }); }
            catch (const std::exception & ex) { r["grammar_error"] = ex.what(); }
            try { r["lazy"] = build_grammar([&](const common_grammar_builder & b) { arena.build_grammar(b, true); }); }
            catch (const std::exception & ex) { r["lazy_error"] = ex.what(); }
            json parses = json::array();
            for (auto & t : c.at("inputs")) {
                std::string text;
                std::vector<llama_token> toks;
                if (t.is_string()) { text = t.get<std::string>(); toks.assign(text.size(), LLAMA_TOKEN_NULL); }
                else for (auto & piece : t) {
                    std::string pc = piece[0].get<std::string>();
                    if (pc.empty()) continue;
                    toks.push_back(piece[1].get<int>());
                    toks.resize(toks.size() + pc.size() - 1, LLAMA_TOKEN_NULL);
                    text += pc;
                }
                bool all_prefixes = c.value("prefixes", true);
                for (size_t n = all_prefixes ? 0 : text.size(); n <= text.size(); n++) {
                    bool partial = n < text.size();
                    for (int complete_flag = 0; complete_flag < 2; complete_flag++) {
                        common_peg_parse_flags flags = complete_flag ? COMMON_PEG_PARSE_FLAG_NONE : COMMON_PEG_PARSE_FLAG_LENIENT;
                        if (!partial && !complete_flag) flags |= COMMON_PEG_PARSE_FLAG_COMPLETE;
                        common_peg_parse_context ctx(text.substr(0, n), std::vector<llama_token>(toks.begin(), toks.begin() + n), flags);
                        json e = json::object();
                        try {
                            auto res = arena.parse(ctx);
                            e["type"] = common_peg_parse_result_type_name(res.type);
                            e["end"] = res.end;
                            json nodes = json::array();
                            ctx.ast.visit(res, [&](const common_peg_ast_node & node) {
                                json nd = json::array();
                                nd.push_back(node.rule); nd.push_back(node.tag); nd.push_back(node.start); nd.push_back(node.end);
                                nd.push_back(node.is_partial); nd.push_back(node.sanitized_text());
                                nodes.push_back(nd);
                            });
                            e["nodes"] = nodes;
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
            }
            r["parses"] = parses;
        } catch (const std::exception & ex) {
            r["error"] = ex.what();
        }
        out.push_back(r);
    }
    std::cout << out.dump(1) << "\n";
}
