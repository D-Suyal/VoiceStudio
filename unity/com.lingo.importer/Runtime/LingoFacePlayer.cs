using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace Lingo.Importer
{
    /// <summary>One generated line: its audio and up to two face versions to compare.</summary>
    [Serializable]
    public sealed class LingoLine
    {
        public string name;
        public string note;
        public AudioClip audio;
        [Tooltip("face.json from the rules (lingo.expression).")]
        public TextAsset rules;
        [Tooltip("face_a2f.json from NVIDIA Audio2Face-3D.")]
        public TextAsset audio2Face;
    }

    /// <summary>
    /// Plays a line's face on the character in sync with its audio, with a panel for a
    /// blind A/B comparison of the two face versions. Verdicts go to a CSV in the project
    /// folder. Runs before the CC BoneDriver so it reads this frame's weights.
    /// </summary>
    [DefaultExecutionOrder(-500)]
    [RequireComponent(typeof(AudioSource))]
    public sealed class LingoFacePlayer : MonoBehaviour
    {
        public Transform character;
        public List<LingoLine> lines = new List<LingoLine>();
        [Tooltip("Hide which version is A and which is B until you vote or press Reveal.")]
        public bool blind = true;
        public bool loop;
        public bool showPanel = true;
        [Range(0f, 2f)] public float headScale = 1f;
        public bool flipHeadYaw, flipHeadPitch, flipHeadRoll;
        [Tooltip("Relative to the Unity project folder.")]
        public string resultsFile = "LingoResults/face_ab.csv";

        AudioSource source;
        readonly Dictionary<TextAsset, LingoFace> faces = new Dictionary<TextAsset, LingoFace>();
        readonly System.Random random = new System.Random();
        readonly Dictionary<string, bool> swapped = new Dictionary<string, bool>();
        LingoFaceDriver driver;
        string driverKey;
        LingoFace face;
        float[] values;
        int lineIndex;
        int playing = -1;
        bool revealed;
        string status = "";

        public LingoLine Current => lines.Count > 0 ? lines[Mathf.Clamp(lineIndex, 0, lines.Count - 1)] : null;

        void Awake()
        {
            source = GetComponent<AudioSource>();
            source.playOnAwake = false;
            source.loop = false;
        }

        void OnDisable() => Stop();

        /// <summary>The face asset shown as A (slot 0) or B (slot 1) for the current line.</summary>
        public TextAsset Slot(int slot)
        {
            var line = Current;
            if (line == null) return null;
            bool swap = IsSwapped(line);
            return (slot == 0) != swap ? line.rules : line.audio2Face;
        }

        public string SlotName(int slot)
        {
            var asset = Slot(slot);
            if (asset == null) return "-";
            if (blind && !revealed) return slot == 0 ? "A" : "B";
            return asset == Current.rules ? "Rules" : "Audio2Face";
        }

        bool IsSwapped(LingoLine line)
        {
            if (!swapped.TryGetValue(line.name ?? "", out bool swap))
            {
                swap = random.Next(2) == 1;
                swapped[line.name ?? ""] = swap;
            }
            return swap;
        }

        public void Play(int slot)
        {
            var line = Current;
            var asset = Slot(slot);
            if (line == null || asset == null || line.audio == null || character == null)
            {
                status = "This line is missing its audio, face file or character.";
                return;
            }
            try
            {
                if (!faces.TryGetValue(asset, out face))
                {
                    face = LingoFace.Parse(asset.text);
                    faces[asset] = face;
                }
            }
            catch (Exception e)
            {
                status = $"{asset.name}: {e.Message}";
                return;
            }
            string key = string.Join(",", face.channels);
            if (driver == null || driverKey != key)
            {
                driver?.Clear();
                driver = new LingoFaceDriver(character, face.channels);
                driverKey = key;
                Debug.Log("[Lingo] " + driver.Report());
            }
            driver.HeadScale = headScale;
            driver.FlipYaw = flipHeadYaw;
            driver.FlipPitch = flipHeadPitch;
            driver.FlipRoll = flipHeadRoll;
            values = new float[face.channels.Length];
            source.clip = line.audio;
            source.timeSamples = 0;
            source.Play();
            playing = slot;
            status = driver.Unmapped.Count > 0 ? driver.Report() : "";
        }

        public void Stop()
        {
            if (source != null) source.Stop();
            playing = -1;
            driver?.Clear();
        }

        public void Move(int step)
        {
            if (lines.Count == 0) return;
            Stop();
            lineIndex = (lineIndex + step + lines.Count) % lines.Count;
            revealed = false;
            status = "";
        }

        void LateUpdate()
        {
            if (playing < 0 || face == null || driver == null) return;
            if (!source.isPlaying)
            {
                if (loop)
                {
                    source.timeSamples = 0;
                    source.Play();
                }
                else
                {
                    Stop();
                    return;
                }
            }
            float seconds = source.clip != null ? source.timeSamples / (float)source.clip.frequency : 0f;
            face.Sample(seconds, values);
            driver.Apply(values);
        }

        /// <summary>Records a verdict: "A", "B" or "same".</summary>
        public void Vote(string verdict)
        {
            var line = Current;
            if (line == null || Slot(0) == null || Slot(1) == null) return;
            string a = Slot(0) == line.rules ? "rules" : "audio2face";
            string b = Slot(1) == line.rules ? "rules" : "audio2face";
            string winner = verdict == "A" ? a : verdict == "B" ? b : "same";
            string path = Path.GetFullPath(Path.Combine(Application.dataPath, "..", resultsFile));
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                bool header = !File.Exists(path);
                using (var writer = new StreamWriter(path, true))
                {
                    if (header) writer.WriteLine("time,line,character,a,b,verdict,winner");
                    writer.WriteLine(string.Join(",", DateTime.Now.ToString("s"), Csv(line.name),
                        Csv(character != null ? character.name : ""), a, b, verdict, winner));
                }
                revealed = true;
                status = $"Saved: A was {SlotName(0)}, B was {SlotName(1)}.";
            }
            catch (IOException e)
            {
                status = "Could not save the verdict: " + e.Message;
            }
        }

        static string Csv(string value)
        {
            value = value ?? "";
            return value.IndexOfAny(new[] { ',', '"', '\n' }) >= 0 ? "\"" + value.Replace("\"", "\"\"") + "\"" : value;
        }

        GUIStyle label, button, title;

        void OnGUI()
        {
            if (!showPanel) return;
            float scale = Mathf.Max(1f, Screen.height / 900f);
            GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));
            if (label == null)
            {
                label = new GUIStyle(GUI.skin.label) { fontSize = 14, wordWrap = true };
                title = new GUIStyle(label) { fontStyle = FontStyle.Bold, fontSize = 16 };
                button = new GUIStyle(GUI.skin.button) { fontSize = 14 };
            }
            GUILayout.BeginArea(new Rect(12, 12, 380, 420), GUI.skin.box);
            var line = Current;
            if (line == null)
            {
                GUILayout.Label("No lines. Use Lingo > Import Line Folders in the editor.", label);
                GUILayout.EndArea();
                return;
            }
            GUILayout.Label($"Line {lineIndex + 1} of {lines.Count}: {line.name}", title);
            if (!string.IsNullOrEmpty(line.note)) GUILayout.Label(line.note, label);
            GUILayout.Space(6);
            GUILayout.BeginHorizontal();
            for (int slot = 0; slot < 2; slot++)
            {
                GUI.enabled = Slot(slot) != null;
                string text = (playing == slot ? "Playing " : "Play ") + SlotName(slot);
                if (GUILayout.Button(text, button, GUILayout.Height(34))) Play(slot);
            }
            GUI.enabled = true;
            if (GUILayout.Button("Stop", button, GUILayout.Height(34))) Stop();
            GUILayout.EndHorizontal();
            loop = GUILayout.Toggle(loop, " Loop", label);
            GUILayout.Space(6);
            GUI.enabled = Slot(0) != null && Slot(1) != null;
            GUILayout.Label("Which looks more natural?", label);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("A", button, GUILayout.Height(30))) Vote("A");
            if (GUILayout.Button("B", button, GUILayout.Height(30))) Vote("B");
            if (GUILayout.Button("Can't tell", button, GUILayout.Height(30))) Vote("same");
            GUILayout.EndHorizontal();
            if (blind && !revealed && GUILayout.Button("Reveal", button)) revealed = true;
            GUI.enabled = true;
            GUILayout.Space(6);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("< Previous", button, GUILayout.Height(30))) Move(-1);
            if (GUILayout.Button("Next >", button, GUILayout.Height(30))) Move(1);
            GUILayout.EndHorizontal();
            if (!string.IsNullOrEmpty(status)) GUILayout.Label(status, label);
            GUILayout.EndArea();
        }
    }
}
