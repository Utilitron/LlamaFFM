package ffm.llama.multimodal;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static org.junit.jupiter.api.Assertions.*;

class SpeechTest {
    
    @Test
    @DisplayName("Should write speech as a 16-bit WAV file, and tell its length")
    void shouldWriteWav() {
        Speech speech = new Speech(new float[]{0f, 1f, -1f, 2f}, 8000, 2);
        assertEquals(2.0 / 8000, speech.duration(), 1e-12);
        ByteBuffer wav = ByteBuffer.wrap(speech.toWav()).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(44 + 8, wav.capacity());
        assertEquals("RIFF", new String(speech.toWav(), 0, 4));
        assertEquals(2, wav.getShort(22));
        assertEquals(8000, wav.getInt(24));
        assertEquals(16, wav.getShort(34));
        assertEquals(8, wav.getInt(40));
        assertEquals(0, wav.getShort(44));
        assertEquals(32767, wav.getShort(46));
        assertEquals(-32767, wav.getShort(48));
        assertEquals(32767, wav.getShort(50), "clipped");
    }
}
