"""Console metadata used by the lifecycle view and the comparable-games explorer.

launch     : North American launch year (approximate; double-check before the final report)
life       : rough active years before the successor took over
successor  : next console from the same maker (for generation handoff markers)
maker      : for coloring

base, tail, share are ONLY used by generate_fake_data.py to fake realistic-looking sales.
"""

PLATFORMS = {
    "PS2":  {"launch": 2000, "life": 7, "successor": "PS3",  "maker": "Sony",      "base": .35, "tail": .03, "share": 14},
    "XB":   {"launch": 2001, "life": 4, "successor": "X360", "maker": "Microsoft", "base": -.1, "tail": .15, "share": 6},
    "GC":   {"launch": 2001, "life": 5, "successor": "Wii",  "maker": "Nintendo",  "base": -.05, "tail": .12, "share": 5},
    "GBA":  {"launch": 2001, "life": 5, "successor": "DS",   "maker": "Nintendo",  "base": .0, "tail": .08, "share": 7},
    "DS":   {"launch": 2004, "life": 7, "successor": "3DS",  "maker": "Nintendo",  "base": .15, "tail": .06, "share": 12},
    "PSP":  {"launch": 2005, "life": 6, "successor": "PSV",  "maker": "Sony",      "base": -.2, "tail": .10, "share": 7},
    "X360": {"launch": 2005, "life": 8, "successor": "XOne", "maker": "Microsoft", "base": .3, "tail": .04, "share": 11},
    "Wii":  {"launch": 2006, "life": 6, "successor": "WiiU", "maker": "Nintendo",  "base": .25, "tail": .14, "share": 10},
    "PS3":  {"launch": 2006, "life": 7, "successor": "PS4",  "maker": "Sony",      "base": .25, "tail": .04, "share": 11},
    "3DS":  {"launch": 2011, "life": 6, "successor": "NS",   "maker": "Nintendo",  "base": .0, "tail": .07, "share": 5},
    "PSV":  {"launch": 2012, "life": 4, "successor": None,   "maker": "Sony",      "base": -.6, "tail": .15, "share": 3},
    "WiiU": {"launch": 2012, "life": 4, "successor": "NS",   "maker": "Nintendo",  "base": -.3, "tail": .18, "share": 3},
    "PS4":  {"launch": 2013, "life": 7, "successor": None,   "maker": "Sony",      "base": .4, "tail": .03, "share": 9},
    "XOne": {"launch": 2013, "life": 7, "successor": None,   "maker": "Microsoft", "base": .1, "tail": .05, "share": 6},
    "NS":   {"launch": 2017, "life": 7, "successor": None,   "maker": "Nintendo",  "base": .35, "tail": .02, "share": 4},
}

MAKER_COLORS = {"Sony": "#185FA5", "Microsoft": "#3B6D11", "Nintendo": "#A32D2D"}
