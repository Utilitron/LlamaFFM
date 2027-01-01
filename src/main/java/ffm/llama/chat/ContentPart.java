package ffm.llama.chat;

import java.util.Objects;

/**
 * A piece of a message's content: text, or a marker where an image or audio clip goes.
 *
 * @param type {@code text} or {@code media_marker}
 * @param text the text, or the marker
 */
public record ContentPart(String type, String text) {
    
    public ContentPart {
        Objects.requireNonNull(type, "type");
        Objects.requireNonNull(text, "text");
    }
    
    public static ContentPart text(String text) {
        return new ContentPart("text", text);
    }
    
    /**
     * A marker where an image or audio clip goes, such as {@link ffm.llama.multimodal.MultimodalProjector#getMarker()}.
     * Use a marker that user text cannot contain.
     */
    public static ContentPart media(String marker) {
        return new ContentPart("media_marker", marker);
    }
    
    public boolean isMedia() {
        return type.equals("media_marker");
    }
}
