"""Data preparation (plan Track 4): from a recording day's files to a data folder.

    ingest      copy device files into sessions/<session>/takes/<take>/raw/, with checksums
    sync        line up every device with the microphone (clap, then cross-correlation)
    master      derived/audio.wav, and derived/segments/<line>.wav from the transcript
    face        Live Link Face CSV -> derived/face.json on the audio timeline at 60 fps
    library     cut library gestures out of body.bvh into library/gestures/
    process     run sync, master and face on every recorded take

Raw files are never changed: everything derived can be rebuilt from them.
Validation (``lingo.validate``) checks the result. Run ``python -m lingo.data --help``.
"""
