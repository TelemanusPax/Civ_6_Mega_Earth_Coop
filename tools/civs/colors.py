"""Two color schemes (or more) for each civilization: (main, second), both as RRGGBB. The first is the default.
Main fills the land, banners and unit flags, second draws the symbol and the inner border line.

  python tools/civs/colors.py      the pairs that look most alike
"""
SCHEMES = {
    # name of the scheme, main, second
    "BRITAIN": [("Redcoat", "B5121B", "FFFFFF"), ("Royal Navy", "1B2A5C", "E8C35A")],
    "FRANCE": [("Imperial blue", "1F4FBF", "F4D35E"), ("Tricolour", "F2F2EE", "1F4FBF")],
    "SPAIN": [("Gold and blood", "F2B31C", "9E1B1B"), ("Burgundy", "8C1C3A", "F2C14E")],
    "PRUSSIA": [("Black and white", "17181C", "F2F2F2"), ("Prussian blue", "17395C", "D9DDE3")],
    "AUSTRIA_HUNGARY": [("Pike grey", "8E99A6", "FFE14A"), ("Habsburg gold", "E8C21A", "1A1A1A")],
    "RUSSIA": [("Guards green", "1C4A2E", "E3B23C"), ("Winter palace", "4E988C", "FFFFFF")],
    "OTTOMANS": [("Crimson", "8E0F2C", "F3E9D2"), ("Tulip", "0F7A6C", "F5D9C0")],
    "SOKOTO": [("Savanna green", "58B531", "FFFFFF"), ("Indigo cloth", "2B3270", "BFE0A2")],
    "ASHANTI": [("Kente gold", "E58A12", "161616"), ("Kente green", "14532D", "F6C32B")],
    "ETHIOPIA": [("Highland green", "9CBF1E", "7B1113"), ("Lion gold", "F0D03C", "0B5D35")],
    "ZANZIBAR": [("Clove", "5A2D22", "F3D78B"), ("Red banner", "D43A2A", "FBE7C6")],
    "LUNDA": [("Copper", "C47A4A", "2B1A10"), ("Raffia", "6E5A2B", "F0E2A8")],
    "ZULU": [("Cowhide", "7A4B27", "FFFFFF"), ("Bead work", "2D2A26", "E4572E")],
    "PERSIA": [("Turquoise tile", "1FA6A0", "FBF3DC"), ("Peacock", "0F5E78", "F1C453")],
    "DURRANI": [("Pomegranate", "6B7A2B", "F4E5B5"), ("Lapis", "2E55A5", "E7DDBE")],
    "MUGHAL": [("Emerald", "0E8A56", "F6CF5B"), ("Marble", "EFE8DB", "0E7A4D")],
    "MARATHAS": [("Saffron", "F47A1F", "5A1E0C"), ("Scindia red", "A6301F", "F6A83A")],
    "BENGAL": [("Green delta", "23A03C", "8E0A18"), ("Indigo", "4338B8", "F6D9A0"), ("Muslin", "F3EBD8", "4B3FA0")],
    "KAZAKHS": [("Steppe sky", "49B3E0", "FBE04A"), ("Felt and madder", "C9B79C", "9B2C1F")],
    "QING": [("Imperial yellow", "FFD91A", "123A7A"), ("Bordered blue", "24509E", "FFD84A")],
    "JAPAN": [("Rising sun", "FAFAF7", "C8102E"), ("Iron navy", "2A3448", "F3B6C0")],
    "VIETNAM": [("Vermilion", "E33B1E", "FFE066"), ("Dragon robe", "F5B921", "7F1712")],
    "JAVA": [("Batik purple", "561A66", "F2DDB0"), ("Batik brown", "4B2E1A", "E9C98A")],
    "MAORI": [("Greenstone", "0F4F4A", "E84B3C"), ("Red ochre", "8F2A1C", "F2EFE6")],
    "TLINGIT": [("Glacier", "BFE3EE", "B0201C"), ("Cedar", "7F3B22", "7FD0C7")],
    "LAKOTA": [("Big sky", "2F7FD0", "FFFFFF"), ("Dawn star", "D9482B", "F8E08E")],
    "COMANCHE": [("Dusk plains", "9A6FB0", "FFF1D0"), ("Buffalo robe", "6E5038", "F6E3C0")],
    "UNITED_STATES": [("Continental blue", "24365E", "FFFFFF"), ("Old Glory", "B22234", "F5F5F5")],
    "MEXICO": [("Agave", "84DBA6", "7E1428"), ("Cochineal", "A3163F", "F7E8C8")],
    "GRAN_COLOMBIA": [("Sunrise", "FFBE55", "1B3F8B"), ("Liberator", "1B3F8B", "E8412F")],
    "PERU": [("Highland wool", "F2937F", "6E1423"), ("Andean gold", "E3A53A", "7A1420")],
    "BRAZIL": [("Rainforest", "B9DB2B", "14502C"), ("Empire green", "146B3A", "FFE14D")],
    "MAPUCHE": [("Araucaria sky", "7FA3F0", "10214F"), ("Poncho", "26231F", "E9E1CE")],
}


def rgb(text):
    return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4))


def lab(text):
    r, g, b = ((c / 255 / 12.92 if c <= 10 else ((c / 255 + 0.055) / 1.055) ** 2.4) for c in rgb(text))
    f = [(v ** (1 / 3) if v > 0.008856 else 7.787 * v + 16 / 116) for v in ((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047, 0.2126 * r + 0.7152 * g + 0.0722 * b, (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883)]
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(lab(a), lab(b))) ** 0.5


def pair_distance(a, b):
    """How different two civilizations look: mostly the main color, a little the second."""
    return (distance(a[1], b[1]) ** 2 + (0.45 * distance(a[2], b[2])) ** 2) ** 0.5


if __name__ == "__main__":
    pairs = sorted((pair_distance(SCHEMES[a][0], SCHEMES[b][0]), a, b) for a in SCHEMES for b in SCHEMES if a < b)
    for d, a, b in pairs[:14]:
        print("%5.1f  %s (%s) / %s (%s)" % (d, a, SCHEMES[a][0][0], b, SCHEMES[b][0][0]))
    weak = sorted((distance(m, s), c, n) for c, v in SCHEMES.items() for n, m, s in v)
    print("lowest contrast inside a scheme:", [(round(d), c, n) for d, c, n in weak[:4]])
