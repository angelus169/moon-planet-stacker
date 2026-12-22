MOON AND PLANET STACKER
=======================

HOW TO USE
 1. Select one or more videos in Explorer.
 2. Drag them onto:
      "Stack videos.bat"           - one finished picture per video
      "Stack and join videos.bat"  - the same, plus one combined result:
                                       Moon    -> a mosaic of overlapping views
                                       planets -> one deeper picture (same night,
                                                  same magnification)
 3. Pictures appear in a "Stacked" folder next to the first video.
    Your videos are never changed, and earlier results are never overwritten.

It works with the SeeStar and with the other telescope.

WHAT YOU GET
   name.png            finished picture (black and white for the Moon)
   name_colour.png     Moon in natural colour
   name_mineral.png    Moon with strongly boosted colour (left out for hazy phone
                       videos, because the colours would not be real)
   ..._16bit.tif       the same pictures for further editing

VIDEO TYPES
   Best:   RAW .avi and .ser (8 or 16 bit)
   Works:  .mp4 and .mov, but compression has already removed fine detail
   Not for galaxies, nebulae, stars or the Sun.

TIPS
 - Put "Jupiter" or "Saturn" in the file name. Jupiter then gets rotation
   correction (it also needs the .txt settings file saved beside the video).
 - Close other heavy programs first: big videos use a lot of memory. If a
   video does not fit, the tool uses as many evenly spread frames as it can.
 - 4K phone videos are stacked at half size unless they hold real 4K detail.

OPTIONS (for the command line)
   --sharpen 0.5       gentler (0 = none, 1 = normal, 2 = strong)
   --keep 20           use only the best 20% of frames
   --type moon         force Moon (or planet) if it guesses wrong
   --bayer RGGB        set the camera colour pattern if colours look wrong
   --out FOLDER        save somewhere else

   Example, in PowerShell:
   & "$env:LOCALAPPDATA\siril\venv\Scripts\python.exe" "D:\astophotography\Stacker\stacker.py" "D:\my video.avi" --sharpen 0.7

It uses the Python that comes with Siril (OpenCV and NumPy). If Siril is
removed, the tool stops working until Siril is installed again.

EARLIER VERSIONS
   This folder is a git repository. To see its history, in PowerShell:
   git -C "D:\astophotography\Stacker" log --oneline
   To go back to the version before the phone-video changes:
   git -C "D:\astophotography\Stacker" checkout before-phone-video-changes -- stacker.py
