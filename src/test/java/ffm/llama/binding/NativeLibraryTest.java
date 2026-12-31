package ffm.llama.binding;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

class NativeLibraryTest {
    
    private static final String GOOD = "/native-library-test/good/";
    private static final String DAMAGED = "/native-library-test/damaged/";
    
    @TempDir
    Path cache;
    private String before;
    
    @BeforeEach
    void useTemporaryCache() {
        before = System.setProperty(NativeLibrary.DIRECTORY_PROPERTY, cache.toString());
    }
    
    @AfterEach
    void restoreCache() {
        if (before == null) System.clearProperty(NativeLibrary.DIRECTORY_PROPERTY);
        else System.setProperty(NativeLibrary.DIRECTORY_PROPERTY, before);
    }
    
    @Test
    @DisplayName("Should name platforms as the jar does")
    void shouldNamePlatforms() {
        assertEquals("linux-x64", NativeLibrary.platform("Linux", "amd64"));
        assertEquals("linux-arm64", NativeLibrary.platform("Linux", "aarch64"));
        assertEquals("macos-arm64", NativeLibrary.platform("Mac OS X", "aarch64"));
        assertEquals("macos-x64", NativeLibrary.platform("Mac OS X", "x86_64"));
        assertEquals("windows-x64", NativeLibrary.platform("Windows 11", "amd64"));
        assertEquals("freebsd-x64", NativeLibrary.platform("FreeBSD", "amd64"));
    }
    
    @Test
    @DisplayName("Should unpack every file and return the ones to load in order")
    void shouldUnpack() throws IOException {
        List<Path> libraries = NativeLibrary.unpack(GOOD);
        assertEquals(List.of("base.lib", "main.lib"), libraries.stream().map(p -> p.getFileName().toString()).toList());
        Path directory = libraries.getFirst().getParent();
        assertEquals(cache, directory.getParent());
        assertEquals("base", Files.readString(libraries.getFirst()));
        try (Stream<Path> files = Files.list(directory)) {
            assertEquals(List.of("base.lib", "main.lib", "plugin.lib"),
                    files.map(p -> p.getFileName().toString()).sorted().toList());
        }
    }
    
    @Test
    @DisplayName("Should keep unpacked files and replace incomplete ones")
    void shouldReuse() throws IOException {
        List<Path> libraries = NativeLibrary.unpack(GOOD);
        Files.writeString(libraries.get(0), "BASE"); // Same size, so it counts as unpacked
        Files.writeString(libraries.get(1), "m");
        assertEquals(libraries, NativeLibrary.unpack(GOOD));
        assertEquals("BASE", Files.readString(libraries.get(0)));
        assertEquals("main", Files.readString(libraries.get(1)));
    }
    
    @Test
    @DisplayName("Should refuse a file that does not match its checksum")
    void shouldRefuseDamagedFile() {
        IOException error = assertThrows(IOException.class, () -> NativeLibrary.unpack(DAMAGED));
        assertTrue(error.getMessage().contains("damaged"), error.getMessage());
    }
}
