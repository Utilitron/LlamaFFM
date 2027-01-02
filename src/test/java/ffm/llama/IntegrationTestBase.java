package ffm.llama;

import ffm.llama.binding.LlamaLoader;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;

import java.net.URI;
import java.nio.file.Path;

/**
 * Base class for integration tests that require the native llama library.
 * <p>
 * Automatically skipped if the library cannot be loaded.
 * Provides access to test models via LLAMA_TEST_MODEL_RESOURCE system property.
 * <p>
 * Usage: {@code class MyIT extends IntegrationTestBase}
 */
public abstract class IntegrationTestBase {
    
    /** Skips every test of the class, and of its nested classes, without a library */
    @BeforeAll
    static void requireNativeLibrary() {
        Assumptions.assumeTrue(nativeLibraryAvailable(), "The llama.cpp library is not available");
    }
    
    /**
     * Tries to load the native library the way LlamaFFM does: from LLAMA_LIB_PATH
     * or java.library.path.
     *
     * @return true if the library loaded successfully
     */
    static boolean nativeLibraryAvailable() {
        try {
            LlamaLoader.load();
            return true;
        } catch (UnsatisfiedLinkError | IllegalStateException e) {
            // Set by the test workflow, where a library that does not load is a failure
            if (Boolean.parseBoolean(System.getenv("LLAMA_TEST_REQUIRED"))) throw e;
            System.err.println("Native library not available: " + e.getMessage());
            return false;
        }
    }
    
    /**
     * Gets the test model path from system property or environment variable.
     *
     * @return path to test model, or null if not configured
     */
    protected static String getTestModelPath() {
        String modelPath = System.getProperty("llama.test.model");
        if (modelPath == null) {
            modelPath = System.getenv("LLAMA_TEST_MODEL_RESOURCE");
        }
        return modelPath;
    }
    
    /**
     * Converts a resource name to a file system path.
     *
     * @param resourceName the resource name
     * @return the file system path
     * @throws AssertionError if resource not found
     */
    protected static Path resourceToPath(String resourceName) {
        var url = IntegrationTestBase.class.getClassLoader().getResource(resourceName);
        if (url == null) {
            throw new AssertionError("Test resource not found: " + resourceName);
        }
        return Path.of(URI.create(url.toString()));
    }
    
    /**
     * Checks if a test model is available for integration tests.
     *
     * @return true if test model path is configured
     */
    protected static boolean hasTestModel() {
        String modelPath = getTestModelPath();
        return modelPath != null && !modelPath.isEmpty();
    }
}