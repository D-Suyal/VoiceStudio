using System;
using Newtonsoft.Json;

namespace Lingo.Importer
{
    /// <summary>
    /// One lingo.face/1 document: ARKit 52 blendshapes (0..1) followed by head and eye
    /// angles (degrees) at a fixed frame rate. Angles: yaw positive towards the
    /// character's left, pitch positive up, roll positive towards the left shoulder.
    /// </summary>
    public sealed class LingoFace
    {
        public const string Format = "lingo.face/1";

        [JsonProperty("format")] public string format;
        [JsonProperty("fps")] public int fps;
        [JsonProperty("start")] public float start;
        [JsonProperty("frame_count")] public int frameCount;
        [JsonProperty("channels")] public string[] channels;
        [JsonProperty("source")] public string source;
        [JsonProperty("frames")] public float[][] frames;

        public float Duration => fps > 0 ? start + frameCount / (float)fps : 0f;

        public static LingoFace Parse(string json)
        {
            var face = JsonConvert.DeserializeObject<LingoFace>(json);
            if (face == null || face.format != Format)
                throw new FormatException($"Not a {Format} document.");
            if (face.fps <= 0 || face.channels == null || face.frames == null)
                throw new FormatException("The face document has no fps, channels or frames.");
            if (face.frames.Length != face.frameCount)
                throw new FormatException($"frame_count is {face.frameCount} but there are {face.frames.Length} frames.");
            for (int i = 0; i < face.frames.Length; i++)
            {
                if (face.frames[i] == null || face.frames[i].Length != face.channels.Length)
                    throw new FormatException($"Frame {i} does not have {face.channels.Length} values.");
            }
            return face;
        }

        public int IndexOf(string channel) => Array.IndexOf(channels, channel);

        /// <summary>The values at <paramref name="seconds"/> into the audio, interpolated between frames.</summary>
        public void Sample(float seconds, float[] into)
        {
            if (into.Length < channels.Length)
                throw new ArgumentException("The buffer is smaller than the channel count.", nameof(into));
            if (frameCount == 0)
            {
                Array.Clear(into, 0, channels.Length);
                return;
            }
            float position = (seconds - start) * fps;
            if (position <= 0f)
            {
                Array.Copy(frames[0], into, channels.Length);
                return;
            }
            int last = frameCount - 1;
            if (position >= last)
            {
                Array.Copy(frames[last], into, channels.Length);
                return;
            }
            int index = (int)position;
            float t = position - index;
            float[] a = frames[index], b = frames[index + 1];
            for (int c = 0; c < channels.Length; c++) into[c] = a[c] + (b[c] - a[c]) * t;
        }
    }
}
