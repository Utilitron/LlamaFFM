package ffm.llama.binding;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;

/**
 * The llama.cpp libraries inside the LlamaFFM jar, which <code>native/fetch.py</code> puts there.
 * <p>
 * The system can only load libraries from files, so they are unpacked once into a cache directory.
 * Its name contains a hash of the contents, so versions of LlamaFFM do not disturb each other.
 */
final class NativeLibrary {
    
    /** System property with the directory to unpack the libraries into */
    static final String DIRECTORY_PROPERTY = "llamaffm.native.dir";
    
    /** One line of files.txt */
    private record Entry(String sha256, long size, boolean load, String name) {
        static Entry parse(String line) {
            String[] parts = line.split(" ", 4);
            return new Entry(parts[0], Long.parseLong(parts[1]), parts[2].equals("load"), parts[3]);
        }
    }
    
    private NativeLibrary() {}
    
    /** The name of this platform's directory in the jar, such as linux-x64 */
    static String platform() {
        return platform(System.getProperty("os.name"), System.getProperty("os.arch"));
    }
    
    static String platform(String osName, String osArch) {
        String name = osName.toLowerCase(Locale.ROOT);
        String os = name.startsWith("windows") ? "windows" : name.startsWith("mac") ? "macos" : name;
        String arch = switch (osArch.toLowerCase(Locale.ROOT)) {
            case "amd64", "x86_64" -> "x64";
            case "aarch64" -> "arm64";
            default -> osArch;
        };
        return os + "-" + arch;
    }
    
    /** Where the jar keeps the files of a platform */
    static String resourceDirectory(String platform) {
        return "/ffm/llama/native/" + platform + "/";
    }
    
    static boolean isBundled(String resources) {
        return NativeLibrary.class.getResource(resources + "files.txt") != null;
    }
    
    /**
     * Unpacks the libraries, unless an earlier run already did.
     *
     * @return the libraries to load, in this order
     */
    static List<Path> unpack(String resources) throws IOException {
        byte[] list = read(resources + "files.txt");
        List<Entry> entries = new String(list, StandardCharsets.UTF_8).lines().map(Entry::parse).toList();
        String key = HexFormat.of().formatHex(sha256().digest(list)).substring(0, 16);
        try {
            return unpack(resources, entries, cacheDirectory().resolve(key));
        } catch (IOException e) {
            if (System.getProperty(DIRECTORY_PROPERTY) != null) throw e;
            // No writable home directory, as in some containers
            Path directory = Files.createTempDirectory("LlamaFFM");
            directory.toFile().deleteOnExit();
            List<Path> libraries = unpack(resources, entries, directory);
            // Deleted in reverse order, so the files go before the directory
            entries.forEach(entry -> directory.resolve(entry.name()).toFile().deleteOnExit());
            return libraries;
        }
    }
    
    private static List<Path> unpack(String resources, List<Entry> entries, Path directory) throws IOException {
        Files.createDirectories(directory);
        List<Path> libraries = new ArrayList<>();
        for (Entry entry : entries) {
            Path file = directory.resolve(entry.name());
            if (!isComplete(file, entry)) unpack(resources + entry.name(), entry, file);
            if (entry.load()) libraries.add(file);
        }
        return libraries;
    }
    
    /** Writes to a temporary file first, so that another process never sees half a library. */
    private static void unpack(String resource, Entry entry, Path file) throws IOException {
        byte[] content = read(resource);
        if (!HexFormat.of().formatHex(sha256().digest(content)).equals(entry.sha256())) {
            throw new IOException(resource + " in the LlamaFFM jar is damaged");
        }
        Path temporary = Files.createTempFile(file.getParent(), "unpack", ".tmp");
        try {
            Files.write(temporary, content);
            Files.move(temporary, file, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException e) {
            // Windows does not replace a library that another process has unpacked and loaded in the meantime
            if (!isComplete(file, entry)) throw e;
        } finally {
            Files.deleteIfExists(temporary);
        }
    }
    
    private static boolean isComplete(Path file, Entry entry) throws IOException {
        return Files.isRegularFile(file) && Files.size(file) == entry.size();
    }
    
    static Path cacheDirectory() {
        String configured = System.getProperty(DIRECTORY_PROPERTY);
        if (configured != null) return Path.of(configured).toAbsolutePath();
        String home = System.getProperty("user.home");
        String os = platform();
        String localAppData = System.getenv("LOCALAPPDATA");
        String xdgCache = System.getenv("XDG_CACHE_HOME");
        Path cache;
        if (os.startsWith("windows") && localAppData != null) cache = Path.of(localAppData);
        else if (os.startsWith("macos")) cache = Path.of(home, "Library", "Caches");
        else if (xdgCache != null && Path.of(xdgCache).isAbsolute()) cache = Path.of(xdgCache);
        else cache = Path.of(home, ".cache");
        return cache.resolve("LlamaFFM").toAbsolutePath();
    }
    
    private static byte[] read(String resource) throws IOException {
        try (InputStream in = NativeLibrary.class.getResourceAsStream(resource)) {
            if (in == null) throw new FileNotFoundException(resource + " is not in the LlamaFFM jar");
            return in.readAllBytes();
        }
    }
    
    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new AssertionError(e); // Every Java platform has it
        }
    }
}
