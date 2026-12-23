# Moon and Planet Stacker

![The Moon in black and white, and with boosted mineral colour](docs/moon.jpg)

Drop a video of the Moon, Jupiter or Saturn onto a file and get a finished, sharp picture.
It picks the sharpest frames, lines them up piece by piece, stacks them and sharpens the
result. There is nothing to set up for each video.

Made for smart telescopes such as the SeeStar, planetary cameras, and phones held to an eyepiece.

## Install

You need Windows 10 or 11 and [Python](https://www.python.org/downloads/) 3.10 or newer.

1. On this page, choose **Code → Download ZIP** and unzip it somewhere permanent.
2. Double-click **Install.bat**. It downloads NumPy and OpenCV into a private folder next to the
   tool and changes nothing else on your computer. It is needed only once.

If you have [Siril](https://siril.org) and have already run a Python script in it, you can skip step 2:
the tool will use Siril's Python.

## Use

Select one or more videos in Explorer and drag them onto:

- **Stack videos.bat**: finished pictures from each video.
- **Stack and join videos.bat**: the same, plus one combined result. Overlapping Moon views become a
  mosaic; planet videos from the same night become one deeper picture.

The pictures appear in a `Stacked` folder next to the first video. Your videos are never changed and
earlier results are never overwritten.

| File | What it is |
|---|---|
| `name.png` | Finished picture (black and white for the Moon) |
| `name_colour.png` | Moon in natural colour |
| `name_mineral.png` | Moon with strongly boosted colour, left out for hazy phone videos |
| `..._16bit.tif` | The same pictures for further editing |

## What it can do

One frame of a phone video filmed through an eyepiece, and the stacked result:

![A hazy phone frame next to the sharp stacked result](docs/phone-before-after.jpg)

Two Jupiter videos combined, with the planet's rotation corrected, and Saturn from 1,000 frames:

![Jupiter and Saturn](docs/planets.jpg)

## Videos

- **Best:** RAW `.ser` and uncompressed `.avi`, 8 or 16 bit.
- **Works:** `.mp4` and `.mov`, but compression has already removed fine detail.
- **Jupiter:** keep "Jupiter" in the file name and the capture program's `.txt` file next to the video.
  Both are needed to correct for the planet's rotation. For Saturn, put "Saturn" in the name.
- **Not for** the Sun, stars, galaxies or nebulae.

## Command line

```powershell
.venv\Scripts\python stacker.py "D:\my video.avi" --sharpen 0.7
```

| Option | Meaning |
|---|---|
| `--join` | Also make a mosaic or a combined planet picture |
| `--sharpen 0.5` | Gentler (0 = none, 1 = normal, 2 = strong) |
| `--keep 20` | Use only the best 20% of frames |
| `--type moon` | Force `moon` or `planet` if it guesses wrong |
| `--bayer RGGB` | Set the camera's colour pattern if the colours look wrong |
| `--out FOLDER` | Save somewhere else |

## How it works

1. **Grade** every frame by its fine detail.
2. **Align** the best frames on hundreds of small patches, because moving air bends each frame differently.
3. **Stack** by dropping each camera pixel where it belongs (drizzle). For RAW colour video this uses the
   real colour pixels instead of interpolated ones. Output is doubled in size only when two independent
   half-stacks agree that there is detail at the pixel limit.
4. **Sharpen** with Richardson–Lucy deconvolution, matched to the measured resolution.

## Limits

- Windows only for now.
- Tested with a SeeStar S50 Pro, a ZWO ASI224MC and phone videos. Other cameras may need `--bayer`.
- Large videos need a lot of memory. If one does not fit, the tool uses as many evenly spread frames as it can.
- Overexposed areas stay white: the detail was never recorded.

## Develop

```powershell
.venv\Scripts\python -m unittest discover tests
```

The tests make their own small videos, so no footage is needed. This is a hobby project written with the help
of Claude. Bug reports are welcome, but answers may take a while.

## License

[MIT](LICENSE)
