# Lingo in Unity: face test and importer

The Unity package `unity/com.lingo.importer` plays a line's `face.json` on a 3D
character, in sync with its `audio.wav`. Its panel compares two face versions of
the same line blind: the rules (`face.json`) and Audio2Face (`face_a2f.json`).
It can also bake a face file into an animation clip for Timeline.

## What it does

* **Face shapes.** Each of the 52 ARKit channels is written to every mesh of the
  character that has the matching shape: body, eyelashes, brows and tear lines.
  Character Creator (CC) characters use their own shape names, so a name map turns
  ARKit names into CC names. For example, `mouthFunnel` becomes the four
  `Mouth_Funnel_Up/Down_L/R` shapes.
* **Jaw, teeth, tongue, eyes and head.** On a CC character, the CC tools'
  `BoneDriver` moves these bones from the shape weights. The importer gives the
  head angles to its `Head_Turn_*` and `Head_Tilt_*` shapes. It reads from the
  `BoneDriver` how many degrees each shape turns. Characters without a
  `BoneDriver` get the head and eye angles on their humanoid bones.
* **Name maps.** The importer detects the map from the character's shapes: the
  CC4 Extended map when it finds `Jaw_Open` and `Mouth_Close`, otherwise ARKit
  names unchanged. The CC4 map uses the same names that NVIDIA's Audio2Face Unity
  importer writes for CC characters. When a channel has no shape on the
  character, the Console lists it.

| Character in the `Lingo` Unity project | Shape names | Status |
|---|---|---|
| Camila (Female) | CC4 Extended: `Jaw_Open`, `Mouth_Close`, `Mouth_Smile_L`, `Eye_L_Look_L` | All 52 channels and the head map |
| CC3_Base_Plus (Male) | Older CC names: `Mouth_Corner_Pull_L`, `Mouth_Lips_Together_*`, `Eye_Look_Left_L` | Needs its own map (next) |

## Set it up (once)

1. The Unity project's `Packages/manifest.json` lists
   `"com.lingo.importer": "file:D:/SkillsYard Projects/Lingo/VoiceStudio-Fork/VoiceStudio/unity/com.lingo.importer"`.
   If the repository moves, change this path. Unity then shows a **Lingo** menu.
2. **Lingo → Import Line Folders…** Choose one line folder (with `audio.wav` and
   `face.json`), or a folder of line folders such as
   `D:\Lingo\previews\track3`. The files are copied to `Assets/LingoLines/<line>/`.
3. In the Project window, select the character's prefab, for example
   `Assets/Charachter/Camila/Prefabs/Camila.prefab`. Then choose
   **Lingo → Create Face Test Scene**. This saves
   `Assets/LingoLines/LingoFaceTest_Camila.unity`, with the camera on the face. Your
   other scenes are not changed.

## Compare the two face versions

1. Press **Play**. A panel appears at the top left.
2. Press **Play A**, then **Play B**. Turn on **Loop** to watch one version
   several times.
3. Vote **A**, **B** or **Can't tell**. The panel then reveals which version was
   which. Move to the next line with **Next >**.
4. Votes are saved in `LingoResults/face_ab.csv` in the Unity project folder,
   one row per vote: line, character, which version was A and B, and the winner.

For each line, the player picks at random which version is A. Watch:

* whether the lips close on प, ब, म (p, b, m),
* whether the mouth opens as much as the voice is loud,
* whether the blinks, gaze and head motion look natural.

If the head turns or tilts the wrong way, tick **Flip Head Yaw**, **Flip Head
Pitch** or **Flip Head Roll** on the *Lingo Face Player* object. **Head Scale**
makes the head motion smaller or larger.

## Lines you generate later

Run `python -m lingo.expression animate <folder>` to write `face.json` (see
[expression.md](expression.md)). Import the folder again with **Lingo → Import
Line Folders…**. The import also refreshes the lines of the player in the open
scene. **Lingo → Refresh Lines In Scene** does this alone.

## Bake a clip for Timeline

Open the test scene. Then right-click a face file in `Assets/LingoLines/<line>/`
and choose **Lingo → Bake Face Clip**. This writes `face.anim` next to it, with
curves on the face meshes of the test scene's character. On a CC character, the
`BoneDriver` moves the bones from those curves, also in Timeline and in Edit
mode. Bone turns for characters without a `BoneDriver` are not baked.
