using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using UnityEngine;

namespace Lingo.Importer
{
    /// <summary>
    /// Writes face frames onto a character. Every blendshape is written to each mesh that
    /// has it (body, eyelashes, tear lines). On a Character Creator character the CC
    /// BoneDriver then moves the jaw, teeth, tongue, eyes and head from those weights, so
    /// head angles go to its Head_Turn and Head_Tilt shapes. Characters without one get
    /// the head and eye angles on their humanoid bones instead.
    /// </summary>
    public sealed class LingoFaceDriver
    {
        public const float DefaultDegreesAtFull = 30f;

        public sealed class Shape
        {
            public readonly string Name;
            public readonly List<KeyValuePair<SkinnedMeshRenderer, int>> Slots = new List<KeyValuePair<SkinnedMeshRenderer, int>>();
            public float DegreesAtFull = DefaultDegreesAtFull;

            public Shape(string name) => Name = name;
        }

        readonly struct Link
        {
            public readonly int Channel, Shape;
            public readonly float Weight;

            public Link(int channel, int shape, float weight)
            {
                Channel = channel;
                Shape = shape;
                Weight = weight;
            }
        }

        readonly struct AngleLink
        {
            public readonly int Channel, Positive, Negative;
            public readonly char Axis;

            public AngleLink(int channel, int positive, int negative, char axis)
            {
                Channel = channel;
                Positive = positive;
                Negative = negative;
                Axis = axis;
            }
        }

        sealed class BoneTurn
        {
            public Transform Bone;
            public int Yaw = -1, Pitch = -1, Roll = -1;
            public Quaternion LastBase, LastWritten;
            public bool Written;
        }

        public readonly LingoFaceMap Map;
        public readonly bool HasBoneDriver;
        public readonly List<string> Unmapped = new List<string>();
        public IReadOnlyList<Shape> Shapes => shapes;

        /// <summary>Scales head angles; the flips correct a rig whose turn shapes point the other way.</summary>
        public float HeadScale = 1f;
        public bool FlipYaw, FlipPitch, FlipRoll;

        readonly Transform root;
        readonly List<Shape> shapes = new List<Shape>();
        readonly Dictionary<string, int> shapeIndex = new Dictionary<string, int>();
        readonly List<Link> links = new List<Link>();
        readonly List<AngleLink> angleLinks = new List<AngleLink>();
        readonly List<BoneTurn> bones = new List<BoneTurn>();
        readonly SkinnedMeshRenderer[] renderers;
        readonly float[] weights;
        readonly int channelCount;

        public LingoFaceDriver(Transform root, string[] channels, LingoFaceMap map = null)
        {
            this.root = root;
            channelCount = channels.Length;
            renderers = root.GetComponentsInChildren<SkinnedMeshRenderer>(true);
            Map = map ?? LingoFaceMap.Detect(renderers);
            Component boneDriver = FindBoneDriver(root);
            HasBoneDriver = boneDriver != null;
            Dictionary<string, float> degrees = BoneDriverDegrees(boneDriver);

            var fallbackAngles = new List<int>();
            for (int c = 0; c < channels.Length; c++)
            {
                string channel = channels[c];
                if (Map.TryGetAngle(channel, out var angle))
                {
                    int positive = ShapeIndex(angle.Positive), negative = ShapeIndex(angle.Negative);
                    if (positive >= 0 && negative >= 0)
                    {
                        SetDegrees(positive, degrees);
                        SetDegrees(negative, degrees);
                        angleLinks.Add(new AngleLink(c, positive, negative, Axis(channel)));
                        continue;
                    }
                }
                if (LingoFaceMap.IsAngle(channel))
                {
                    fallbackAngles.Add(c);
                    continue;
                }
                bool any = false;
                foreach (var target in Map.ShapesFor(channel))
                {
                    int s = ShapeIndex(target.Shape);
                    if (s < 0) continue;
                    links.Add(new Link(c, s, target.Weight));
                    any = true;
                }
                if (!any) Unmapped.Add(channel);
            }
            BindBones(channels, fallbackAngles);
            weights = new float[shapes.Count];
        }

        public string Report()
        {
            int mapped = channelCount - Unmapped.Count;
            string text = $"{Map.Name}: {mapped}/{channelCount} channels drive {shapes.Count} shapes"
                          + (HasBoneDriver ? " (CC BoneDriver moves the bones)" : "");
            if (bones.Count > 0) text += $", {bones.Count} bones turned directly";
            if (Unmapped.Count > 0) text += ". Not on this character: " + string.Join(", ", Unmapped);
            return text;
        }

        /// <summary>The 0..100 weight of every shape in <see cref="Shapes"/> for one frame.</summary>
        public void Compute(float[] values, float[] into)
        {
            Array.Clear(into, 0, shapes.Count);
            foreach (var link in links) into[link.Shape] += values[link.Channel] * link.Weight;
            foreach (var link in angleLinks)
            {
                float v = values[link.Channel] * HeadScale * Sign(link.Axis);
                if (v >= 0f) into[link.Positive] += v / shapes[link.Positive].DegreesAtFull;
                else into[link.Negative] += -v / shapes[link.Negative].DegreesAtFull;
            }
            for (int s = 0; s < shapes.Count; s++) into[s] = Mathf.Clamp01(into[s]) * 100f;
        }

        public void Apply(float[] values)
        {
            Compute(values, weights);
            Write(weights);
            foreach (var bone in bones)
            {
                float yaw = bone.Yaw >= 0 ? values[bone.Yaw] * Sign('y') : 0f;
                float pitch = bone.Pitch >= 0 ? values[bone.Pitch] * Sign('p') : 0f;
                float roll = bone.Roll >= 0 ? values[bone.Roll] * Sign('r') : 0f;
                Turn(bone, yaw * HeadScale, pitch * HeadScale, roll * HeadScale);
            }
        }

        /// <summary>Back to the neutral face.</summary>
        public void Clear()
        {
            Array.Clear(weights, 0, weights.Length);
            Write(weights);
            foreach (var bone in bones)
            {
                if (bone.Written && bone.Bone.localRotation == bone.LastWritten) bone.Bone.localRotation = bone.LastBase;
                bone.Written = false;
            }
        }

        void Write(float[] shapeWeights)
        {
            for (int s = 0; s < shapes.Count; s++)
            {
                foreach (var slot in shapes[s].Slots)
                {
                    if (slot.Key != null) slot.Key.SetBlendShapeWeight(slot.Value, shapeWeights[s]);
                }
            }
        }

        float Sign(char axis)
        {
            bool flip = axis == 'y' ? FlipYaw : axis == 'p' ? FlipPitch : FlipRoll;
            return flip ? -1f : 1f;
        }

        static char Axis(string channel) =>
            channel.EndsWith("Yaw", StringComparison.Ordinal) ? 'y' : channel.EndsWith("Pitch", StringComparison.Ordinal) ? 'p' : 'r';

        int ShapeIndex(string name)
        {
            if (shapeIndex.TryGetValue(name, out int existing)) return existing;
            var shape = new Shape(name);
            foreach (var smr in renderers)
            {
                var mesh = smr.sharedMesh;
                if (mesh == null) continue;
                int index = mesh.GetBlendShapeIndex(name);
                if (index >= 0) shape.Slots.Add(new KeyValuePair<SkinnedMeshRenderer, int>(smr, index));
            }
            int result = shape.Slots.Count > 0 ? shapes.Count : -1;
            if (result >= 0) shapes.Add(shape);
            shapeIndex[name] = result;
            return result;
        }

        void SetDegrees(int shape, Dictionary<string, float> degrees)
        {
            if (degrees.TryGetValue(shapes[shape].Name, out float d) && d >= 1f) shapes[shape].DegreesAtFull = d;
        }

        /// <summary>Head and eye angles go to humanoid bones when no shapes or CC BoneDriver take them.</summary>
        void BindBones(string[] channels, List<int> angleChannels)
        {
            if (angleChannels.Count == 0) return;
            var animator = root.GetComponentInChildren<Animator>();
            bool human = animator != null && animator.isHuman;
            foreach (int c in angleChannels)
            {
                string channel = channels[c];
                bool eye = channel.StartsWith("leftEye", StringComparison.Ordinal) || channel.StartsWith("rightEye", StringComparison.Ordinal);
                // The CC BoneDriver already turns the eyes from the eyeLook shapes.
                if (eye && HasBoneDriver) continue;
                HumanBodyBones which = channel.StartsWith("leftEye", StringComparison.Ordinal) ? HumanBodyBones.LeftEye
                    : channel.StartsWith("rightEye", StringComparison.Ordinal) ? HumanBodyBones.RightEye
                    : HumanBodyBones.Head;
                Transform bone = human ? animator.GetBoneTransform(which) : null;
                if (bone == null)
                {
                    Unmapped.Add(channel);
                    continue;
                }
                BoneTurn turn = bones.Find(b => b.Bone == bone);
                if (turn == null)
                {
                    turn = new BoneTurn { Bone = bone };
                    bones.Add(turn);
                }
                char axis = Axis(channel);
                if (axis == 'y') turn.Yaw = c;
                else if (axis == 'p') turn.Pitch = c;
                else turn.Roll = c;
            }
        }

        /// <summary>Turns a bone about the character's own axes, on top of whatever posed it this frame.</summary>
        void Turn(BoneTurn turn, float yaw, float pitch, float roll)
        {
            Transform bone = turn.Bone;
            Quaternion current = bone.localRotation;
            Quaternion baseLocal = turn.Written && current == turn.LastWritten ? turn.LastBase : current;
            bone.localRotation = baseLocal;
            Quaternion delta = Quaternion.AngleAxis(-yaw, root.up) * Quaternion.AngleAxis(-pitch, root.right)
                               * Quaternion.AngleAxis(roll, root.forward);
            bone.rotation = delta * bone.rotation;
            turn.LastBase = baseLocal;
            turn.LastWritten = bone.localRotation;
            turn.Written = true;
        }

        static Component FindBoneDriver(Transform root)
        {
            foreach (var behaviour in root.GetComponentsInChildren<MonoBehaviour>(true))
            {
                if (behaviour != null && behaviour.GetType().Name == "BoneDriver") return behaviour;
            }
            return null;
        }

        /// <summary>How far each CC expression turns its bone at full weight, read from the BoneDriver's glossary.</summary>
        static Dictionary<string, float> BoneDriverDegrees(Component driver)
        {
            var result = new Dictionary<string, float>();
            if (driver == null) return result;
            var smr = driver.GetComponent<SkinnedMeshRenderer>();
            Mesh mesh = smr != null ? smr.sharedMesh : null;
            if (!(Field(Field(driver, "glossary"), "ExpressionsByBone") is IEnumerable byBone)) return result;
            foreach (object bone in byBone)
            {
                if (!(Field(bone, "Expressions") is IEnumerable expressions)) continue;
                foreach (object expression in expressions)
                {
                    string name = null;
                    if (mesh != null && Field(expression, "BlendShapeIndex") is int index && index >= 0 && index < mesh.blendShapeCount)
                        name = mesh.GetBlendShapeName(index);
                    if (string.IsNullOrEmpty(name)) name = Field(expression, "ExpressionName") as string;
                    if (string.IsNullOrEmpty(name) || !(Field(expression, "Rotation") is Quaternion rotation)) continue;
                    float degrees = Quaternion.Angle(Quaternion.identity, rotation);
                    if (!result.TryGetValue(name, out float old) || degrees > old) result[name] = degrees;
                }
            }
            return result;
        }

        static object Field(object target, string name) =>
            target?.GetType().GetField(name, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(target);
    }
}
