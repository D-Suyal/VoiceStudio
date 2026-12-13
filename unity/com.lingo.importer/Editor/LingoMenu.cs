using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Lingo.Importer.Editor
{
    /// <summary>Lingo menu: bring generated lines into the project, build a face test scene, bake clips.</summary>
    public static class LingoMenu
    {
        public const string LinesFolder = "Assets/LingoLines";
        static readonly string[] LineFiles = { "audio.wav", "face.json", "face_a2f.json", "meta.json", "emotion.json" };

        [MenuItem("Lingo/Import Line Folders...", priority = 1)]
        public static void ImportLineFolders()
        {
            string chosen = EditorUtility.OpenFolderPanel("Choose a line folder, or a folder of line folders", "D:/Lingo", "");
            if (string.IsNullOrEmpty(chosen)) return;
            var folders = LineFoldersUnder(chosen);
            if (folders.Count == 0)
            {
                EditorUtility.DisplayDialog("Lingo", "No line folders found. A line folder holds audio.wav and face.json.", "OK");
                return;
            }
            string root = Path.GetFullPath(Path.Combine(Application.dataPath, "..", LinesFolder));
            foreach (string folder in folders)
            {
                string target = Path.Combine(root, Path.GetFileName(folder));
                Directory.CreateDirectory(target);
                foreach (string file in LineFiles)
                {
                    string from = Path.Combine(folder, file);
                    if (File.Exists(from)) File.Copy(from, Path.Combine(target, file), true);
                }
            }
            AssetDatabase.Refresh();
            int players = RefreshPlayers();
            Debug.Log($"[Lingo] Imported {folders.Count} line(s) into {LinesFolder}; updated {players} face player(s) in the open scene.");
        }

        static List<string> LineFoldersUnder(string chosen)
        {
            bool IsLine(string dir) => File.Exists(Path.Combine(dir, "audio.wav")) && File.Exists(Path.Combine(dir, "face.json"));
            if (IsLine(chosen)) return new List<string> { chosen };
            return Directory.GetDirectories(chosen).Where(IsLine).OrderBy(d => d, StringComparer.Ordinal).ToList();
        }

        /// <summary>Every imported line under Assets/LingoLines.</summary>
        public static List<LingoLine> ImportedLines()
        {
            var lines = new List<LingoLine>();
            if (!AssetDatabase.IsValidFolder(LinesFolder)) return lines;
            foreach (string dir in AssetDatabase.GetSubFolders(LinesFolder).OrderBy(d => d, StringComparer.Ordinal))
            {
                var line = new LingoLine
                {
                    name = Path.GetFileName(dir),
                    audio = AssetDatabase.LoadAssetAtPath<AudioClip>(dir + "/audio.wav"),
                    rules = AssetDatabase.LoadAssetAtPath<TextAsset>(dir + "/face.json"),
                    audio2Face = AssetDatabase.LoadAssetAtPath<TextAsset>(dir + "/face_a2f.json"),
                    note = Note(AssetDatabase.LoadAssetAtPath<TextAsset>(dir + "/meta.json")),
                };
                if (line.audio != null && line.rules != null) lines.Add(line);
            }
            return lines;
        }

        static string Note(TextAsset meta)
        {
            if (meta == null) return "";
            try
            {
                var json = JObject.Parse(meta.text);
                var parts = new List<string>();
                if (json["emotion"] != null) parts.Add("Emotion: " + json["emotion"] + (json["intensity"] != null ? " " + json["intensity"] : ""));
                if (json["engine"] != null) parts.Add("Voice: " + json["engine"]);
                return string.Join("   ", parts);
            }
            catch (Exception)
            {
                return "";
            }
        }

        [MenuItem("Lingo/Refresh Lines In Scene", priority = 2)]
        public static void RefreshLinesMenu()
        {
            int players = RefreshPlayers();
            if (players == 0) EditorUtility.DisplayDialog("Lingo", "There is no Lingo Face Player in the open scene.", "OK");
        }

        static int RefreshPlayers()
        {
            var lines = ImportedLines();
#if UNITY_6000_7_OR_NEWER
            var players = UnityEngine.Object.FindObjectsByType<LingoFacePlayer>(FindObjectsInactive.Include);
#else
            var players = UnityEngine.Object.FindObjectsByType<LingoFacePlayer>(FindObjectsInactive.Include, FindObjectsSortMode.None);
#endif
            foreach (var player in players)
            {
                Undo.RecordObject(player, "Refresh Lingo lines");
                player.lines = lines;
                EditorUtility.SetDirty(player);
                EditorSceneManager.MarkSceneDirty(player.gameObject.scene);
            }
            return players.Length;
        }

        [MenuItem("Lingo/Create Face Test Scene", priority = 20)]
        public static void CreateFaceTestScene()
        {
            GameObject prefab = SelectedPrefab();
            if (prefab == null)
            {
                EditorUtility.DisplayDialog("Lingo", "Select the character first: its prefab in the Project window (for example Camila), or the character in the scene.", "OK");
                return;
            }
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
            var character = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene);
            character.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);

            var camera = Camera.main;
            Transform head = FindHead(character.transform);
            if (camera != null && head != null)
            {
                Vector3 face = head.position + character.transform.up * 0.07f;
                camera.transform.position = face + character.transform.forward * 0.75f;
                camera.transform.LookAt(face);
                camera.fieldOfView = 25f;
                camera.nearClipPlane = 0.05f;
            }

            var playerObject = new GameObject("Lingo Face Player");
            var audio = playerObject.AddComponent<AudioSource>();
            audio.playOnAwake = false;
            audio.spatialBlend = 0f;
            var player = playerObject.AddComponent<LingoFacePlayer>();
            player.character = character.transform;
            player.lines = ImportedLines();

            if (!AssetDatabase.IsValidFolder(LinesFolder)) AssetDatabase.CreateFolder("Assets", "LingoLines");
            string path = $"{LinesFolder}/LingoFaceTest_{prefab.name}.unity";
            EditorSceneManager.SaveScene(scene, path);
            Selection.activeObject = playerObject;
            Debug.Log($"[Lingo] Saved {path} with {player.lines.Count} line(s). Press Play and use the panel.");
        }

        static GameObject SelectedPrefab()
        {
            var selected = Selection.activeGameObject;
            if (selected == null) return null;
            if (PrefabUtility.IsPartOfPrefabAsset(selected)) return selected.transform.root.gameObject;
            var root = PrefabUtility.GetOutermostPrefabInstanceRoot(selected);
            return root != null ? PrefabUtility.GetCorrespondingObjectFromSource(root) : null;
        }

        static Transform FindHead(Transform root)
        {
            var animator = root.GetComponentInChildren<Animator>();
            if (animator != null && animator.isHuman)
            {
                var bone = animator.GetBoneTransform(HumanBodyBones.Head);
                if (bone != null) return bone;
            }
            return root.GetComponentsInChildren<Transform>(true)
                .FirstOrDefault(t => t.name.EndsWith("_Head", StringComparison.Ordinal) || t.name == "Head");
        }

        [MenuItem("Assets/Lingo/Bake Face Clip", true)]
        static bool CanBake() => Selection.objects.OfType<TextAsset>().Any();

        /// <summary>
        /// Bakes the selected face JSON files into .anim clips for the character of the
        /// open scene's Lingo Face Player. The clip holds the blendshape curves; on a CC
        /// character its BoneDriver moves the jaw, eyes and head from them, also in Timeline.
        /// </summary>
        [MenuItem("Assets/Lingo/Bake Face Clip")]
        public static void BakeFaceClip()
        {
            var player = UnityEngine.Object.FindAnyObjectByType<LingoFacePlayer>(FindObjectsInactive.Include);
            if (player == null || player.character == null)
            {
                EditorUtility.DisplayDialog("Lingo", "Open a scene with a Lingo Face Player and its character first (Lingo > Create Face Test Scene).", "OK");
                return;
            }
            foreach (var asset in Selection.objects.OfType<TextAsset>())
            {
                LingoFace face;
                try
                {
                    face = LingoFace.Parse(asset.text);
                }
                catch (Exception e)
                {
                    Debug.LogWarning($"[Lingo] {asset.name} is not a face file: {e.Message}");
                    continue;
                }
                string assetPath = AssetDatabase.GetAssetPath(asset);
                string clipPath = Path.ChangeExtension(assetPath, ".anim");
                AssetDatabase.CreateAsset(Bake(face, player.character, player), clipPath);
                Debug.Log($"[Lingo] Baked {clipPath}");
            }
            AssetDatabase.SaveAssets();
        }

        public static AnimationClip Bake(LingoFace face, Transform character, LingoFacePlayer settings = null)
        {
            var driver = new LingoFaceDriver(character, face.channels);
            if (settings != null)
            {
                driver.HeadScale = settings.headScale;
                driver.FlipYaw = settings.flipHeadYaw;
                driver.FlipPitch = settings.flipHeadPitch;
                driver.FlipRoll = settings.flipHeadRoll;
            }
            var animator = character.GetComponentInChildren<Animator>();
            Transform root = animator != null ? animator.transform : character;
            int shapes = driver.Shapes.Count;
            var keys = new Keyframe[shapes][];
            for (int s = 0; s < shapes; s++) keys[s] = new Keyframe[face.frameCount];
            var weights = new float[shapes];
            for (int f = 0; f < face.frameCount; f++)
            {
                driver.Compute(face.frames[f], weights);
                float time = face.start + f / (float)face.fps;
                for (int s = 0; s < shapes; s++) keys[s][f] = new Keyframe(time, weights[s]);
            }
            var clip = new AnimationClip { frameRate = face.fps };
            var bindings = new List<EditorCurveBinding>();
            var curves = new List<AnimationCurve>();
            for (int s = 0; s < shapes; s++)
            {
                Linear(keys[s]);
                foreach (var slot in driver.Shapes[s].Slots)
                {
                    string path = AnimationUtility.CalculateTransformPath(slot.Key.transform, root);
                    bindings.Add(EditorCurveBinding.FloatCurve(path, typeof(SkinnedMeshRenderer), "blendShape." + driver.Shapes[s].Name));
                    curves.Add(new AnimationCurve(keys[s]));
                }
            }
            AnimationUtility.SetEditorCurves(clip, bindings.ToArray(), curves.ToArray());
            return clip;
        }

        static void Linear(Keyframe[] keys)
        {
            for (int i = 0; i < keys.Length; i++)
            {
                float left = i > 0 ? (keys[i].value - keys[i - 1].value) / (keys[i].time - keys[i - 1].time) : 0f;
                float right = i < keys.Length - 1 ? (keys[i + 1].value - keys[i].value) / (keys[i + 1].time - keys[i].time) : 0f;
                keys[i].inTangent = left;
                keys[i].outTangent = right;
            }
        }
    }
}
