package ffm.llama.grammar;

import ffm.llama.json.Json;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Runs the cases of llama.cpp's tests/test-json-schema-to-grammar.cpp, which give the expected grammar of each schema
 */
class JsonSchemaGrammarTest {
    
    private static String trim(String text) {
        return text.strip().replaceAll("(^|\n)[ \t]+", "$1");
    }
    
    @TestFactory
    Stream<DynamicTest> shouldMatchLlamaCpp() throws IOException {
        String cases;
        try (InputStream in = JsonSchemaGrammarTest.class.getResourceAsStream("/grammar/json-schema-cases.json")) {
            cases = new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
        @SuppressWarnings("unchecked")
        List<Map<String, Object>> list = (List<Map<String, Object>>) Json.parse(cases);
        return list.stream().map(test -> DynamicTest.dynamicTest((String) test.get("name"), () -> {
            String schema = (String) test.get("schema");
            if (test.get("status").equals("SUCCESS")) {
                assertEquals(trim((String) test.get("grammar")), trim(JsonSchemaGrammar.convert(schema)), schema);
            } else {
                assertThrows(IllegalArgumentException.class, () -> JsonSchemaGrammar.convert(schema), schema);
            }
        }));
    }
}
