package ffm.llama.multimodal;

import java.nio.file.Path;

/**
 * How a video is read into a prompt, as llama.cpp's {@code mtmd_helper_video_init_params}
 *
 * @param fps                 frames to take each second. 0 or less takes every frame of the video
 * @param timestampIntervalMs how often to write the time into the prompt, such as {@code [1m05.0s]}. 0 or less writes none.
 *                            Models with a video format of their own, such as Qwen3-VL and LFM3, write the time their own way
 * @param soundtrack          whether a model that hears a video's sound, such as LFM3-Omni, gets it
 * @param ffmpegDirectory     the directory with the {@code ffmpeg} and {@code ffprobe} programs, or null to find them on the PATH
 * @param decoder             reads the video instead of ffmpeg, or null for ffmpeg. libmtmd needs ffmpeg only when it is
 *                            built with {@code MTMD_VIDEO}
 */
public record VideoOptions(float fps, long timestampIntervalMs, boolean soundtrack, Path ffmpegDirectory, VideoDecoder decoder) {
    
    /** llama.cpp's defaults: 4 frames a second, the time every 5 seconds, with the soundtrack, and ffmpeg */
    public static VideoOptions defaults() {
        return new VideoOptions(4f, 5000, true, null, null);
    }
    
    public VideoOptions withFps(float fps) {
        return new VideoOptions(fps, timestampIntervalMs, soundtrack, ffmpegDirectory, decoder);
    }
    
    public VideoOptions withTimestampInterval(long milliseconds) {
        return new VideoOptions(fps, milliseconds, soundtrack, ffmpegDirectory, decoder);
    }
    
    public VideoOptions withSoundtrack(boolean soundtrack) {
        return new VideoOptions(fps, timestampIntervalMs, soundtrack, ffmpegDirectory, decoder);
    }
    
    public VideoOptions withFfmpegDirectory(Path directory) {
        return new VideoOptions(fps, timestampIntervalMs, soundtrack, directory, decoder);
    }
    
    public VideoOptions withDecoder(VideoDecoder decoder) {
        return new VideoOptions(fps, timestampIntervalMs, soundtrack, ffmpegDirectory, decoder);
    }
}
