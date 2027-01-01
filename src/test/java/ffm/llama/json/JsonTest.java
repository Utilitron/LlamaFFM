package ffm.llama.json;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class JsonTest {
    
    @Test
    void shouldReadAndWrite() {
        String text = "{\"b\":[1,-2.5,true,null,\"x\\n\\u00e9\\\"\"],\"a\":{}}";
        Object value = Json.parse(" " + text + " ");
        assertEquals(List.of("b", "a"), List.copyOf(((Map<?, ?>) value).keySet()));
        assertEquals(text.replace("\\u00e9", "é"), Json.write(value));
        assertEquals(Long.MAX_VALUE, Json.parse("9223372036854775807"));
        assertInstanceOf(Double.class, Json.parse("9223372036854775808"));
        for (String invalid : List.of("", "{", "[1,]", "01", "1.", "\"a", "{\"a\" 1}", "tru", "1 2")) {
            assertThrows(IllegalArgumentException.class, () -> Json.parse(invalid), invalid);
        }
    }
    
    @Test
    void shouldWriteNumbersAsLlamaCpp() {
        // nlohmann::json's format
        assertEquals("1.0", Json.number(1));
        assertEquals("1.5", Json.number(1.5));
        assertEquals("-0.25", Json.number(-0.25));
        assertEquals("0.0001", Json.number(1e-4));
        assertEquals("1e-05", Json.number(1e-5));
        assertEquals("100000000000000.0", Json.number(1e14));
        assertEquals("1e+16", Json.number(1e16));
        assertEquals("1.2345e+20", Json.number(1.2345e20));
        assertEquals("0.1", Json.number(0.1));
    }
}
