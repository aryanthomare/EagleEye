try:
    import winsound
except ImportError:  # not Windows
    pass
else:
    winsound.Beep = lambda *_: None  # lens calibration beeps on each captured view, out loud
