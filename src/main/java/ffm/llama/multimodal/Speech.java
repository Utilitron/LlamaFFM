package ffm.llama.multimodal;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Audio that a model has spoken
 *
 * @param samples    from -1 to 1, the channels interleaved
 * @param sampleRate samples a second, for each channel
 * @param channels   1 for mono, 2 for stereo
 */
public record Speech(float[] samples, int sampleRate, int channels) {
    
    /** Length in seconds */
    public double duration() {
        return sampleRate > 0 && channels > 0 ? (double) samples.length / channels / sampleRate : 0;
    }
    
    /** The audio as a WAV file, 16-bit PCM */
    public byte[] toWav() {
        int dataSize = samples.length * 2;
        ByteBuffer out = ByteBuffer.allocate(44 + dataSize).order(ByteOrder.LITTLE_ENDIAN);
        out.put("RIFF".getBytes()).putInt(36 + dataSize).put("WAVE".getBytes());
        out.put("fmt ".getBytes()).putInt(16).putShort((short) 1).putShort((short) channels).putInt(sampleRate)
                .putInt(sampleRate * channels * 2).putShort((short) (channels * 2)).putShort((short) 16);
        out.put("data".getBytes()).putInt(dataSize);
        for (float sample : samples) {
            float clamped = Math.max(-1f, Math.min(1f, sample));
            out.putShort((short) Math.round(clamped * 32767f));
        }
        return out.array();
    }
}
