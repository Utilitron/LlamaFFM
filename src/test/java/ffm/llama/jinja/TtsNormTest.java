package ffm.llama.jinja;

import ffm.llama.json.Json;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** The text normalization cases of llama.cpp's tests/test-jinja.cpp, with the same expected output */
class TtsNormTest {
    
    /** The dictionaries of test_tts_dicts(), which stand for a model's */
    private static final TtsNorm.Functions FUNCTIONS = new TtsNorm.Functions(Map.of(
            "lex", new TtsNorm.Dictionary(
                    List.of("", "Zed", "big", "hello", "list", "null", "read", "w1", "w2", "zoo", "été", "日"),
                    List.of("\"empty\"", "\"z3d\"", "123456789012345678901234567890", "\"h@loU\"", "[1,2,null]", "null",
                            "{\"DEFAULT\":\"rid\",\"VBD\":\"rEd\"}", "{\"a\":1.5,\"b\":-2}", "{\"a\":0.25}", "\"zu\"", "\"ete\"", "\"ni\"")),
            "other", new TtsNorm.Dictionary(List.of("hello"), List.of("\"bonjour\"")),
            "empty", new TtsNorm.Dictionary(List.of(), List.of()),
            "bad", new TtsNorm.Dictionary(List.of("deep", "json"), List.of("[".repeat(200) + "]".repeat(200), "{not json"))),
            null);
    
    private static String render(String source, Map<String, ?> variables, boolean speech) {
        Template.Variables vars = new Template.Variables();
        if (speech) vars.speech(FUNCTIONS);
        variables.forEach(vars::trusted);
        StringBuilder out = new StringBuilder();
        for (Template.Part part : Template.parse(source).renderParts(vars, ZonedDateTime.now())) out.append(part.text());
        return out.toString();
    }
    
    private static String render(String source, String text) {
        return render(source, Map.of("text", text), true);
    }
    
    private static void assertError(String source, String expected) {
        Exception e = assertThrows(Exception.class, () -> render(source, Map.of(), true));
        assertTrue(String.valueOf(e.getMessage()).contains(expected), "expected error: " + expected + ", got: " + e.getMessage());
    }
    
    @Test
    void onlySpeechTemplatesHaveTheFunctions() {
        assertEquals("False", render("{{ tts_norm_scan is defined }}", Map.of(), false));
        assertEquals("True", render("{{ tts_dict is defined }}", Map.of(), true));
    }
    
    @Test
    void patterns() {
        assertEquals("[word:abc][-: ][num:123][-:, ][word:x][num:9]",
                render("{%- for s in tts_norm_scan(text, [['num', '%d+'], ['word', '%a+']]) -%}[{{ s.rule or '-' }}:{{ s.text }}]{%- endfor -%}", "abc 123, x9"));
        assertEquals("3|50|2;7||2;",
                render("{%- for s in tts_norm_scan(text, [['money', '%$(%d+)(?:%.(%d%d))?']]) -%}"
                        + "{%- if s.rule -%}{%- set whole, cents = s.groups -%}{{ whole }}|{{ cents }}|{{ s.groups | length }};{%- endif -%}"
                        + "{%- endfor -%}", "$3.50 and $7"));
        assertEquals("the <ordinal:3rd> of <number:10> or <number:4>three",
                render("{%- for s in tts_norm_scan(text, {'ordinal': '%d+(?:st|nd|rd|th)%b', 'number': '%d+'}) -%}"
                        + "{%- if s.rule -%}<{{ s.rule }}:{{ s.text }}>{%- else -%}{{ s.text }}{%- endif -%}"
                        + "{%- endfor -%}", "the 3rd of 10 or 4three"));
        // Unlike a regular expression, (?:a|ab)c never matches "abc", and %d+0 never matches
        assertEquals("[-:abc ][match:ac]",
                render("{%- for s in tts_norm_scan(text, '(?:a|ab)c') -%}[{{ s.rule or '-' }}:{{ s.text }}]{%- endfor -%}", "abc ac"));
        assertEquals("100 20|X X", render("{{ tts_norm_sub(text, '%d+0', 'X') }}|{{ tts_norm_sub(text, '%d+', 'X') }}", "100 20"));
        assertEquals("123-4 # #", render("{{ tts_norm_sub(text, '%d{3}-%d{2,}', '#') }}", "123-4 123-45 123-456789"));
        assertEquals("GPT-5 is minus 5, (minus 3)", render("{{ tts_norm_sub(text, '(?<!%w)-(%d+)', 'minus %1') }}", "GPT-5 is -5, (-3)"));
        assertEquals("at 10h30 or 1:234", render("{{ tts_norm_sub(text, '(%d%d?):(%d%d)(?!%d)', '%1h%2') }}", "at 10:30 or 1:234"));
        assertEquals("up 50 percent (50%) 100%", render("{{ tts_norm_sub(text, '(%d+)%%', '%1 percent (%0) 100%%') }}", "up 50%"));
        assertEquals("R 2 D 2 café 2 4 K",
                render("{{ tts_norm_sub(tts_norm_sub(text, '(%a)(%d)', '%1 %2'), '(%d)(%a)', '%1 %2') }}", "R2D2 café2 4K"));
        assertEquals("doctor Who and doctor No, not Mdr.", render("{{ tts_norm_sub(text, '(?i)%bdr%.', 'doctor') }}", "Dr. Who and dr. No, not Mdr."));
        assertEquals("<5> & <6>!| 5  6", render("{{ tts_norm_sub(text, '[$€£]%s*(%d+)', '<%1>') }}|{{ tts_norm_sub(text, '[^%w%s]', '') }}", "€ 5 & $6!"));
        assertEquals("你好 world 世界", render("{{ tts_norm_sub(text, '(%h) +(%h)', '%1%2') }}", "你 好 world 世界"));
        // Codepoints outside the BMP count as one
        assertEquals("<😀>x", render("{{ tts_norm_sub(text, '(%p)', '<%1>') }}", "😀x"));
    }
    
    @Test
    void miniNormalizer() {
        String source = "{%- set ones = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',"
                + "                'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'] -%}\n"
                + "{%- set tens = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'] -%}\n"
                + "{%- macro num(n) -%}{{ ones[n] if n < 20 else tens[(n / 10) | int] ~ ('-' ~ ones[n % 10] if n % 10 else '') }}{%- endmacro -%}\n"
                + "{%- for s in tts_norm_scan(text, [\n"
                + "    ['money',   '%$(%d+)(?:%.(%d%d))?'],\n"
                + "    ['percent', '(%d+)%%'],\n"
                + "    ['time',    '(%d%d?):(%d%d)(?!%d)'],\n"
                + "    ['neg',     '(?<!%w)-(%d+)'],\n"
                + "    ['number',  '%d+'],\n"
                + "]) -%}\n"
                + "{%- if s.rule == 'money' -%}{%- set whole, cents = s.groups -%}{{ num(whole | int) }} dollars{{ ' and ' ~ num(cents | int) ~ ' cents' if cents else '' }}\n"
                + "{%- elif s.rule == 'percent' -%}{{ num(s.groups[0] | int) }} percent\n"
                + "{%- elif s.rule == 'time' -%}{%- set h, m = s.groups -%}{{ num(h | int) }} {{ num(m | int) }}\n"
                + "{%- elif s.rule == 'neg' -%}minus {{ num(s.groups[0] | int) }}\n"
                + "{%- elif s.rule == 'number' -%}{{ num(s.text | int) }}\n"
                + "{%- else -%}{{ s.text }}\n"
                + "{%- endif -%}\n"
                + "{%- endfor -%}";
        assertEquals("It costs three dollars and fifty cents, twenty percent off, at ten forty-five, minus five degrees, seven cats.",
                render(source, "It costs $3.50, 20% off, at 10:45, -5 degrees, 7 cats."));
    }
    
    @Test
    void patternErrors() {
        assertError("{{ tts_norm_scan('x', '(a') }}", "expected ')' to close group");
        assertError("{{ tts_norm_scan('x', 'a)') }}", "unbalanced ')'");
        assertError("{{ tts_norm_scan('x', '*a') }}", "nothing to repeat");
        assertError("{{ tts_norm_scan('x', 'a+?') }}", "multiple quantifiers");
        assertError("{{ tts_norm_scan('x', 'a{2,1}') }}", "quantifier max is smaller than min");
        assertError("{{ tts_norm_scan('x', '%b+') }}", "zero-width assertion cannot be repeated");
        assertError("{{ tts_norm_scan('x', '%q') }}", "unknown escape '%q'");
        assertError("{{ tts_norm_scan('x', 'a]') }}", "unescaped ']'");
        assertError("{{ tts_norm_scan('x', '(?<n>a)') }}", "unknown group type");
        assertError("{{ tts_norm_scan('x', '(?<=ab)c') }}", "lookbehind must contain exactly one codepoint matcher");
        assertError("{{ tts_norm_sub('x', '(a)', '%2') }}", "group %2 does not exist");
        assertError("{{ tts_norm_scan('x', 1) }}", "rules must be a string, a dict or a list");
        assertError("{{ tts_norm_scan('x', 'a(?i)') }}", "(?i) is only allowed at the start of the pattern");
        assertError("{{ tts_norm_scan('x', 'a{1001}') }}", "repetition count exceeds 1000");
        assertThrows(TemplateException.class, () -> new TtsNorm.Pattern("a".repeat(4097)));
    }
    
    @Test
    void dictionaries() {
        assertEquals("h@loU|rEd|True|3", render("{{ tts_dict('lex', 'hello') }}|{{ tts_dict('lex', 'read').VBD }}|{{ tts_dict('lex', 'read') is mapping }}|{{ tts_dict('lex', 'list')[1] + 1 }}", Map.of(), true));
        assertEquals("True|True|True|True", render("{{ tts_dict('lex', 'nope') is none }}|{{ tts_dict('lex', 'hell') is none }}|{{ tts_dict('lex', 'hello!') is none }}|{{ tts_dict('lex', 'Hello') is none }}", Map.of(), true));
        assertEquals("empty|z3d|zu|ete|ni", render("{{ tts_dict('lex', '') }}|{{ tts_dict('lex', 'Zed') }}|{{ tts_dict('lex', 'zoo') }}|{{ tts_dict('lex', 'été') }}|{{ tts_dict('lex', '日') }}", Map.of(), true));
        assertEquals("True", render("{{ tts_dict('lex', 'null') is none }}", Map.of(), true));
        assertEquals("True|True", render("{{ tts_dict('lex', 'big') > 9000000000000000000 }}|{{ tts_dict('lex', 'big') is number }}", Map.of(), true));
        assertEquals("bonjour|True|True", render("{{ tts_dict('other', 'hello') }}|{{ tts_dict('other', 'zoo') is none }}|{{ tts_dict('empty', 'hello') is none }}", Map.of(), true));
        assertEquals("1.75|-2.0", render("{%- set ws = [tts_dict('lex', 'w1'), tts_dict('lex', 'w2')] -%}"
                + "{{ ws | map(attribute='a', default=0.0) | sum }}|{{ ws | map(attribute='b', default=0.0) | sum }}", Map.of(), true));
        
        assertError("{{ tts_dict('nope', 'a') }}", "unknown dictionary 'nope'");
        assertError("{{ tts_dict('lex', 1) }}", "expected value of type");
        assertError("{{ tts_dict('lex') }}", "expected between 2 and 2 arguments");
        assertError("{{ tts_dict('bad', 'json') }}", "parse error");
        assertError("{{ tts_dict('bad', 'deep') }}", "levels deep");
    }
    
    @Test
    void aKeyWithoutAValueIsAnError() {
        TtsNorm.Dictionary dict = new TtsNorm.Dictionary(List.of("a", "m"), List.of("1"));
        assertThrows(TemplateException.class, () -> dict.find("m"));
        assertEquals("1", dict.find("a"));
    }
    
    @Test
    void everyKeyOfALargeDictionaryIsFound() {
        List<String> keys = new ArrayList<>(), values = new ArrayList<>();
        for (int i = 0; i < 1000; i++) {
            keys.add(String.format("k%04d", i));
            values.add(Integer.toString(i));
        }
        TtsNorm.Dictionary dict = new TtsNorm.Dictionary(keys, values);
        for (int i = 0; i < 1000; i++) assertEquals(Integer.toString(i), dict.find(keys.get(i)));
        assertNull(dict.find("k"));
        assertNull(dict.find("k10000"));
        assertNull(dict.find("a"));
    }
    
    /** The model file is not trusted: with keys in any order, a hit must still be an entry of the dictionary */
    @Test
    void randomKeysInAnyOrder() {
        String alphabet = "ab\t\n\u00ff\"{";
        Random rng = new Random(42);
        for (int i = 0; i < 20000; i++) {
            int n = rng.nextInt(8);
            List<String> keys = new ArrayList<>(), values = new ArrayList<>();
            for (int j = 0; j < n; j++) {
                keys.add(random(rng, alphabet));
                values.add(Integer.toString(j));
            }
            String key = random(rng, alphabet);
            String value = new TtsNorm.Dictionary(keys, values).find(key);
            if (value != null) {
                boolean found = false;
                for (int j = 0; j < n; j++) found |= keys.get(j).equals(key) && values.get(j).equals(value);
                assertTrue(found);
            }
        }
    }
    
    private static String random(Random rng, String alphabet) {
        StringBuilder s = new StringBuilder();
        for (int k = rng.nextInt(3); k > 0; k--) s.append(alphabet.charAt(rng.nextInt(alphabet.length())));
        return s.toString();
    }
    
    @Test
    void pronunciations() {
        TtsNorm.Functions g2p = new TtsNorm.Functions(Map.of(), word -> word.equals("cat") ? "K AE1 T" : "");
        Template.Variables vars = new Template.Variables().speech(g2p);
        String out = Template.parse("{{ tts_g2p('cat') }}|{{ tts_g2p('zzz') is none }}").renderParts(vars, ZonedDateTime.now()).getFirst().text();
        assertEquals("K AE1 T|True", out);
        assertEquals("True", render("{{ tts_g2p('cat') is none }}", Map.of(), true));
    }
    
    /** The speech templates of three models, with llama.cpp's variables and expected prompts */
    @TestFactory
    Stream<DynamicTest> modelTemplates() throws IOException {
        @SuppressWarnings("unchecked")
        Map<String, List<Map<String, String>>> all = (Map<String, List<Map<String, String>>>) Json.parse(read("cases.json"));
        List<DynamicTest> tests = new ArrayList<>();
        for (Map.Entry<String, List<Map<String, String>>> e : all.entrySet()) {
            String source = read(e.getKey());
            for (Map<String, String> c : e.getValue()) {
                tests.add(DynamicTest.dynamicTest(e.getKey() + " " + c.get("language") + ": " + c.get("text"), () -> assertEquals(c.get("expected"),
                        render(source, Map.of("messages", List.of(Map.of("role", "user", "content", c.get("text"))),
                                "language", c.get("language"), "voice", ""), true))));
            }
        }
        assertFalse(tests.isEmpty());
        return tests.stream();
    }
    
    private static String read(String name) throws IOException {
        try (InputStream in = TtsNormTest.class.getResourceAsStream("/chat/tts/" + name)) {
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
    }
}
