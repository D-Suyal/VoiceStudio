using System;
using System.Collections.Generic;
using UnityEngine;

namespace Lingo.Importer
{
    /// <summary>
    /// How face channels reach a character's blendshapes. A channel can drive several
    /// shapes (ARKit mouthFunnel is four shapes on a Character Creator face), and a head
    /// angle drives one shape per direction, scaled by the degrees that shape turns.
    /// </summary>
    public sealed class LingoFaceMap
    {
        public readonly struct Target
        {
            public readonly string Shape;
            public readonly float Weight;

            public Target(string shape, float weight)
            {
                Shape = shape;
                Weight = weight;
            }
        }

        /// <summary>A head angle channel: positive values drive one shape, negative ones the other.</summary>
        public readonly struct AngleTarget
        {
            public readonly string Positive;
            public readonly string Negative;

            public AngleTarget(string positive, string negative)
            {
                Positive = positive;
                Negative = negative;
            }
        }

        public readonly string Name;
        readonly Dictionary<string, Target[]> shapes;
        readonly Dictionary<string, AngleTarget> angles;
        readonly bool passThrough;

        LingoFaceMap(string name, Dictionary<string, Target[]> shapes, Dictionary<string, AngleTarget> angles, bool passThrough)
        {
            Name = name;
            this.shapes = shapes;
            this.angles = angles;
            this.passThrough = passThrough;
        }

        /// <summary>The shapes a blendshape channel drives (none for an angle or an unknown channel).</summary>
        public Target[] ShapesFor(string channel)
        {
            if (shapes.TryGetValue(channel, out var targets)) return targets;
            if (passThrough && !IsAngle(channel)) return new[] { new Target(channel, 1f) };
            return Array.Empty<Target>();
        }

        public bool TryGetAngle(string channel, out AngleTarget target) => angles.TryGetValue(channel, out target);

        public static bool IsAngle(string channel) => channel.EndsWith("Yaw", StringComparison.Ordinal)
                                                       || channel.EndsWith("Pitch", StringComparison.Ordinal)
                                                       || channel.EndsWith("Roll", StringComparison.Ordinal);

        /// <summary>Characters whose shapes already carry the ARKit names.</summary>
        public static LingoFaceMap Arkit() =>
            new LingoFaceMap("ARKit names", new Dictionary<string, Target[]>(), new Dictionary<string, AngleTarget>(), true);

        /// <summary>
        /// Reallusion Character Creator 4 (Extended facial profile). The same names the
        /// NVIDIA Audio2Face Unity importer writes for CC characters; L and R are the
        /// character's own sides.
        /// </summary>
        public static LingoFaceMap CharacterCreator()
        {
            var shapes = new Dictionary<string, Target[]>();
            foreach (string row in CcRows)
            {
                string[] parts = row.Split('=');
                string[] names = parts[1].Split('+');
                var targets = new Target[names.Length];
                for (int i = 0; i < names.Length; i++) targets[i] = new Target(names[i], 1f);
                shapes[parts[0]] = targets;
            }
            var angles = new Dictionary<string, AngleTarget>
            {
                ["headYaw"] = new AngleTarget("Head_Turn_L", "Head_Turn_R"),
                ["headPitch"] = new AngleTarget("Head_Turn_Up", "Head_Turn_Down"),
                ["headRoll"] = new AngleTarget("Head_Tilt_L", "Head_Tilt_R"),
            };
            return new LingoFaceMap("Character Creator 4", shapes, angles, false);
        }

        /// <summary>Character Creator if the character has its shape names, otherwise ARKit names.</summary>
        public static LingoFaceMap Detect(IEnumerable<SkinnedMeshRenderer> renderers)
        {
            foreach (var smr in renderers)
            {
                var mesh = smr.sharedMesh;
                if (mesh != null && mesh.GetBlendShapeIndex("Jaw_Open") >= 0 && mesh.GetBlendShapeIndex("Mouth_Close") >= 0)
                    return CharacterCreator();
            }
            return Arkit();
        }

        static readonly string[] CcRows =
        {
            "eyeBlinkLeft=Eye_Blink_L",
            "eyeBlinkRight=Eye_Blink_R",
            "eyeLookDownLeft=Eye_L_Look_Down",
            "eyeLookDownRight=Eye_R_Look_Down",
            "eyeLookUpLeft=Eye_L_Look_Up",
            "eyeLookUpRight=Eye_R_Look_Up",
            "eyeLookInLeft=Eye_L_Look_R",
            "eyeLookOutLeft=Eye_L_Look_L",
            "eyeLookInRight=Eye_R_Look_L",
            "eyeLookOutRight=Eye_R_Look_R",
            "eyeSquintLeft=Eye_Squint_L",
            "eyeSquintRight=Eye_Squint_R",
            "eyeWideLeft=Eye_Wide_L",
            "eyeWideRight=Eye_Wide_R",
            "jawForward=Jaw_Forward",
            "jawLeft=Jaw_L",
            "jawRight=Jaw_R",
            "jawOpen=Jaw_Open",
            "mouthClose=Mouth_Close",
            "mouthFunnel=Mouth_Funnel_Up_L+Mouth_Funnel_Up_R+Mouth_Funnel_Down_L+Mouth_Funnel_Down_R",
            "mouthPucker=Mouth_Pucker_Up_L+Mouth_Pucker_Up_R+Mouth_Pucker_Down_L+Mouth_Pucker_Down_R",
            "mouthLeft=Mouth_L",
            "mouthRight=Mouth_R",
            "mouthSmileLeft=Mouth_Smile_L",
            "mouthSmileRight=Mouth_Smile_R",
            "mouthFrownLeft=Mouth_Frown_L",
            "mouthFrownRight=Mouth_Frown_R",
            "mouthDimpleLeft=Mouth_Dimple_L",
            "mouthDimpleRight=Mouth_Dimple_R",
            "mouthStretchLeft=Mouth_Stretch_L",
            "mouthStretchRight=Mouth_Stretch_R",
            "mouthRollLower=Mouth_Roll_In_Lower_L+Mouth_Roll_In_Lower_R",
            "mouthRollUpper=Mouth_Roll_In_Upper_L+Mouth_Roll_In_Upper_R",
            "mouthShrugLower=Mouth_Shrug_Lower",
            "mouthShrugUpper=Mouth_Shrug_Upper",
            "mouthPressLeft=Mouth_Press_L",
            "mouthPressRight=Mouth_Press_R",
            "mouthLowerDownLeft=Mouth_Down_Lower_L",
            "mouthLowerDownRight=Mouth_Down_Lower_R",
            "mouthUpperUpLeft=Mouth_Up_Upper_L",
            "mouthUpperUpRight=Mouth_Up_Upper_R",
            "browDownLeft=Brow_Drop_L",
            "browDownRight=Brow_Drop_R",
            "browInnerUp=Brow_Raise_Inner_L+Brow_Raise_Inner_R",
            "browOuterUpLeft=Brow_Raise_Outer_L",
            "browOuterUpRight=Brow_Raise_Outer_R",
            "cheekPuff=Cheek_Puff_L+Cheek_Puff_R",
            "cheekSquintLeft=Cheek_Raise_L",
            "cheekSquintRight=Cheek_Raise_R",
            "noseSneerLeft=Nose_Sneer_L",
            "noseSneerRight=Nose_Sneer_R",
            "tongueOut=Tongue_Out",
        };
    }
}
