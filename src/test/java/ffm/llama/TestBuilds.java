package ffm.llama;

import ffm.llama.binding.AdapterBindings;
import ffm.llama.binding.MtmdBindings;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Skips a test that needs what the llama.cpp build under test does not have, so each build can run the whole suite */
public final class TestBuilds {
    
    private TestBuilds() {}
    
    /** Skip unless the loaded libmtmd has the function, which came with the named build */
    public static void assumeMtmd(String function, String since) {
        assumeTrue(MtmdBindings.has(function), "The loaded libmtmd is older than " + since + ": it has no " + function);
    }
    
    /**
     * Skip if the loaded libllama does not know the model's architecture. llama.cpp keeps the names of the
     * architectures it knows as strings in the library, and has no function that lists them
     */
    public static void assumeArchitecture(Path model) {
        String architecture = AdapterBindings.metadataString(model.toString(), "general.architecture");
        String library = System.getenv("LLAMA_LIB_PATH");
        if (architecture == null || library == null) return;
        byte[] bytes;
        try {
            bytes = Files.readAllBytes(Path.of(library));
        } catch (IOException e) {
            return;
        }
        byte[] name = ("\0" + architecture + "\0").getBytes(StandardCharsets.US_ASCII);
        assumeTrue(indexOf(bytes, name) >= 0, "The loaded llama.cpp does not know the architecture " + architecture);
    }
    
    private static int indexOf(byte[] bytes, byte[] part) {
        outer:
        for (int i = 0; i <= bytes.length - part.length; i++) {
            for (int j = 0; j < part.length; j++) if (bytes[i + j] != part[j]) continue outer;
            return i;
        }
        return -1;
    }
}
