package ffm.llama.multimodal;

/**
 * Reads videos for llama.cpp in place of ffmpeg, as {@code mtmd_helper_video_decoder}. llama.cpp calls it from the
 * thread that reads the media or tokenizes the prompt. Exceptions are reported to llama.cpp as a failure to read.
 */
public interface VideoDecoder {
    
    /**
     * Open a video
     *
     * @param file the whole file
     * @return the video, or null if this decoder cannot read it
     */
    Video open(byte[] file);
    
    /** An open video. llama.cpp calls {@link #start} once, then {@link #readAudio}, then {@link #readFrame} until the end */
    interface Video extends AutoCloseable {
        
        /** Width as shown, with rotation and the pixel aspect ratio applied */
        int width();
        
        /** Height as shown */
        int height();
        
        /** Frames a second of the video */
        float fps();
        
        /** Number of frames, or -1 if not known */
        default int frameCount() {
            return -1;
        }
        
        /** Length in seconds, or -1 if not known */
        default float duration() {
            return frameCount() > 0 && fps() > 0 ? frameCount() / fps() : -1;
        }
        
        /**
         * Called once, with the size that every frame must have
         *
         * @param fps the frames a second llama.cpp wants
         * @return true if this decoder gives frames at that rate itself, false to have llama.cpp pick frames by their number
         */
        default boolean start(int width, int height, float fps) {
            return false;
        }
        
        /**
         * Read the next frame in the order it is shown
         *
         * @param rgb where to put its pixels: three bytes for each, red, green and blue, row by row from the top left,
         *            scaled to the size given to {@link #start}. Null to skip the frame
         * @return false at the end of the video
         */
        boolean readFrame(byte[] rgb, int width, int height);
        
        /**
         * The soundtrack, for models that hear it: one channel from -1 to 1, starting at the first frame
         *
         * @return the samples at this rate, or null if there is no sound
         */
        default float[] readAudio(int sampleRate) {
            return null;
        }
        
        @Override
        default void close() {}
    }
}
