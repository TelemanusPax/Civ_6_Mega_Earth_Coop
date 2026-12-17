"""Converts real latitude and longitude to tiles of this map.

The original map is drawn by hand: Europe and Japan are enlarged, oceans are narrowed. So instead
of a map projection, a smooth surface is fitted through places that can be recognised on the map.
"""
import numpy as np

# name, latitude, longitude, tile x, tile y
LANDMARKS = [
    # --- North America ---
    ("Alaska Peninsula", 56.0, -160.0, 163, 99), ("Kodiak", 57.5, -153.5, 166, 98),
    ("Unalaska", 53.9, -166.5, 164, 92), ("Cape Prince of Wales", 65.6, -168.1, 156, 105),
    ("Point Barrow", 71.3, -156.8, 160, 110), ("Haida Gwaii", 53.0, -132.0, 169, 93),
    ("Vancouver Island", 49.6, -125.5, 171, 91), ("Seattle", 47.6, -122.3, 173, 88),
    ("San Francisco", 37.8, -122.4, 172, 79), ("Los Angeles", 34.0, -118.2, 174, 74),
    ("Cabo San Lucas", 22.9, -109.9, 176, 65), ("Tenochtitlan", 19.4, -99.1, 184, 61),
    ("Cancun", 21.2, -86.8, 195, 63), ("La Venta", 18.1, -94.0, 190, 59), ("Panama", 9.0, -79.5, 199, 51),
    ("Florida Keys", 25.2, -80.7, 201, 66), ("Cape Hatteras", 35.3, -75.5, 206, 77),
    ("Washington", 38.9, -77.0, 206, 80), ("Cape Cod", 42.0, -70.0, 209, 82), ("Halifax", 44.6, -63.6, 213, 85),
    ("Cape Breton", 46.5, -60.5, 216, 89), ("St. John's", 47.6, -52.7, 221, 90),
    ("Cape Farewell", 59.8, -43.9, 223, 100), ("Labrador coast", 56.0, -61.0, 217, 95),
    ("James Bay", 51.2, -80.0, 200, 89), ("Churchill", 58.8, -94.2, 190, 99), ("Chicago", 41.9, -87.6, 196, 84),
    ("New Orleans", 30.0, -90.0, 193, 70), ("Brownsville", 25.9, -97.2, 187, 68),
    ("Veracruz", 19.2, -96.1, 187, 61), ("San Antonio", 29.4, -98.5, 187, 70), ("Ottawa", 45.4, -75.7, 206, 87),
    ("Saskatoon", 52.1, -106.6, 183, 92), ("Denver", 39.7, -105.0, 184, 80), ("St. Louis", 38.6, -90.2, 192, 80),
    ("Cuba west", 21.9, -84.9, 197, 64), ("Cuba east", 20.2, -74.1, 202, 61), ("Hispaniola", 19.0, -71.0, 205, 59),
    ("Jamaica", 18.0, -77.3, 200, 58), ("Puerto Rico", 18.2, -66.4, 212, 59), ("Trinidad", 10.5, -61.3, 215, 52),
    ("Baffin Island", 68.5, -70.0, 208, 107), ("Ellesmere", 79.0, -80.0, 202, 113),
    # --- South America ---
    ("Punta Parinas", -4.7, -81.3, 198, 37), ("Guayaquil", -2.2, -79.9, 199, 40), ("Bogota", 4.6, -74.1, 203, 49),
    ("Caracas", 10.5, -66.9, 208, 51), ("Cayenne", 4.9, -52.3, 218, 46), ("Belem", -1.4, -48.5, 222, 42),
    ("Cabo Branco", -7.1, -34.8, 228, 37), ("Salvador", -13.0, -38.5, 226, 32), ("Rio de Janeiro", -22.9, -43.2, 219, 24),
    ("Porto Alegre", -30.0, -51.2, 216, 18), ("Buenos Aires", -34.6, -58.4, 209, 12),
    ("Punta del Este", -35.0, -55.0, 213, 15), ("Cape Horn", -55.9, -67.3, 209, 1), ("Falklands", -51.7, -59.0, 215, 6),
    ("Santiago", -33.4, -70.6, 205, 13), ("Antofagasta", -23.6, -70.4, 205, 22), ("Arica", -18.5, -70.3, 204, 27),
    ("Nazca", -14.8, -75.0, 203, 28), ("Lima", -12.0, -77.0, 201, 33), ("Cusco", -13.5, -72.0, 202, 32),
    ("Galapagos", -0.6, -90.5, 192, 44), ("Manaus", -3.1, -60.0, 212, 40), ("Lake Titicaca", -15.8, -69.4, 207, 29),
    # --- Pacific ---
    ("Hawaii", 19.6, -155.5, 160, 60), ("Honolulu", 21.3, -157.9, 157, 62), ("Kiritimati", 1.9, -157.4, 160, 46),
    ("Marquesas", -9.0, -140.0, 170, 33), ("Tahiti", -17.6, -149.4, 164, 29), ("Easter Island", -27.1, -109.4, 179, 21),
    ("Midway", 28.2, -177.4, 151, 66), ("Guam", 13.4, 144.8, 131, 54), ("Pohnpei", 6.9, 158.2, 144, 45),
    ("Fiji", -17.8, 178.0, 150, 31), ("Vanuatu", -16.0, 167.0, 144, 31), ("New Caledonia", -21.3, 165.5, 142, 25),
    ("Cape Reinga", -34.4, 172.7, 147, 17), ("Auckland", -36.9, 174.8, 149, 15), ("East Cape", -37.7, 178.5, 151, 13),
    ("Wellington", -41.3, 174.8, 150, 11), ("Christchurch", -43.5, 172.6, 147, 6), ("Invercargill", -46.4, 168.4, 144, 2),
    # --- Europe ---
    ("Iceland", 64.9, -18.5, 3, 106), ("Dublin", 53.3, -6.3, 8, 95), ("London", 51.5, -0.1, 15, 90),
    ("Land's End", 50.1, -5.7, 9, 87), ("John o'Groats", 58.6, -3.1, 13, 103), ("Shetland", 60.4, -1.3, 15, 109),
    ("Brest", 48.4, -4.5, 9, 84), ("Paris", 48.9, 2.35, 17, 84), ("Finisterre", 42.9, -9.3, 5, 75),
    ("Lisbon", 38.7, -9.1, 5, 69), ("Madrid", 40.4, -3.7, 10, 71), ("Gibraltar", 36.1, -5.35, 9, 64),
    ("Barcelona", 41.4, 2.2, 15, 74), ("Geneva", 46.2, 6.1, 21, 81), ("Rome", 41.9, 12.5, 26, 73),
    ("Sicily", 37.5, 14.0, 29, 65), ("Lecce", 40.2, 18.3, 31, 69), ("Malta", 35.9, 14.5, 29, 63),
    ("Sardinia", 40.1, 9.0, 23, 70), ("Athens", 38.0, 23.7, 37, 68), ("Crete", 35.2, 24.9, 39, 65),
    ("Constantinople", 41.0, 29.0, 40, 74), ("Preslav", 43.2, 26.8, 39, 77), ("Buda", 47.5, 19.0, 31, 82),
    ("Berlin", 52.5, 13.4, 27, 89), ("Warsaw", 52.2, 21.0, 33, 89), ("Vilnius", 54.7, 25.3, 37, 92),
    ("Skagen", 57.7, 10.6, 26, 97), ("Brussels", 50.8, 4.35, 20, 87), ("Stockholm", 59.3, 18.1, 32, 99),
    ("Oslo", 59.9, 10.7, 27, 100), ("Bergen", 60.4, 5.3, 23, 102), ("Trondheim", 63.4, 10.4, 26, 105),
    ("North Cape", 71.2, 25.8, 37, 112), ("Moscow", 55.75, 37.6, 47, 93), ("Sevastopol", 44.6, 33.5, 47, 82),
    ("Astrakhan", 46.3, 48.0, 57, 84), ("Northern Urals", 65.0, 61.0, 69, 101), ("Southern Urals", 53.0, 58.5, 68, 90),
    # --- Africa ---
    ("Canaries", 28.3, -15.8, 4, 56), ("Cape Verde", 15.0, -24.0, 0, 50), ("Cap Blanc", 20.8, -17.0, 6, 53),
    ("Dakar", 14.7, -17.4, 6, 47), ("Monrovia", 6.3, -10.8, 9, 42), ("Kumasi", 6.7, -1.6, 17, 44),
    ("Lagos", 6.5, 3.4, 20, 42), ("Douala", 4.0, 9.7, 24, 41), ("Libreville", 0.4, 9.5, 25, 37),
    ("Luanda", -8.8, 13.2, 26, 30), ("Walvis Bay", -22.9, 14.5, 25, 21), ("Cape Town", -33.9, 18.4, 32, 10),
    ("Cape Agulhas", -34.8, 20.0, 34, 8), ("Durban", -29.9, 31.0, 39, 13), ("Maputo", -26.0, 32.6, 41, 16),
    ("Mozambique Island", -15.0, 40.7, 45, 25), ("Zanzibar", -6.2, 39.2, 45, 31), ("Mogadishu", 2.0, 45.3, 47, 37),
    ("Cape Guardafui", 11.8, 51.3, 53, 43), ("Djibouti", 11.6, 43.1, 48, 45), ("Suez", 30.0, 32.6, 43, 60),
    ("Alexandria", 31.2, 29.9, 38, 61), ("Thebes", 25.7, 32.6, 42, 56), ("Meroe", 16.9, 33.7, 43, 47),
    ("Tunis", 36.8, 10.2, 22, 65), ("Algiers", 36.7, 3.0, 16, 64), ("Fez", 34.0, -5.0, 9, 61),
    ("Madagascar north", -12.0, 49.3, 51, 27), ("Madagascar south", -25.6, 45.2, 47, 17),
    ("Lake Victoria", -1.0, 33.0, 41, 35), ("Lake Chad", 13.0, 14.0, 30, 47), ("Timbuktu", 16.8, -3.0, 17, 53),
    ("Johannesburg", -26.2, 28.0, 36, 19), ("Kinshasa", -4.3, 15.3, 28, 34), ("Addis Ababa", 9.0, 38.7, 46, 43),
    # --- Western and Central Asia ---
    ("Cyprus", 35.1, 33.2, 44, 66), ("Jerusalem", 31.8, 35.2, 46, 62), ("Yerevan", 40.2, 44.5, 56, 72),
    ("Mecca", 21.4, 39.8, 48, 52), ("Aden", 12.8, 45.0, 50, 46), ("Ras al Hadd", 22.5, 59.8, 61, 53),
    ("Babylon", 32.5, 44.4, 52, 65), ("Uruk", 31.3, 45.6, 54, 62), ("Hormuz", 26.3, 56.3, 59, 56),
    ("Persepolis", 29.9, 52.9, 62, 65), ("Kabul", 34.5, 69.2, 70, 69), ("Samarkand", 39.6, 67.0, 70, 75),
    ("Aral Sea", 45.0, 60.0, 67, 82), ("Lake Balkhash", 46.5, 75.0, 78, 86), ("Socotra", 12.5, 54.0, 58, 44),
    # --- South and East Asia ---
    ("Karachi", 24.9, 67.0, 70, 58), ("Delhi", 28.6, 77.2, 80, 65), ("Mumbai", 19.0, 72.8, 75, 52),
    ("Cape Comorin", 8.1, 77.5, 80, 41), ("Chennai", 13.0, 80.3, 82, 46), ("Kandy", 7.3, 80.6, 83, 41),
    ("Kolkata", 22.6, 88.4, 88, 58), ("Everest", 28.0, 86.9, 87, 67), ("Andamans", 12.0, 92.8, 92, 49),
    ("Yangon", 16.8, 96.2, 95, 54), ("Singapore", 1.35, 103.8, 103, 39), ("Ayutthaya", 14.35, 100.5, 97, 52),
    ("Ca Mau", 8.6, 104.7, 104, 47), ("Hanoi", 21.0, 105.8, 103, 60), ("Hainan", 19.2, 109.7, 106, 57),
    ("Hong Kong", 22.3, 114.2, 110, 60), ("Taiwan", 23.7, 121.0, 115, 60), ("Shanghai", 31.2, 121.5, 115, 68),
    ("Shandong", 37.4, 122.6, 115, 76), ("Beijing", 39.9, 116.4, 110, 81), ("Xi'an", 34.3, 108.9, 107, 74),
    ("Seoul", 37.6, 127.0, 118, 77), ("Busan", 35.1, 129.0, 120, 73), ("Vladivostok", 43.1, 131.9, 121, 82),
    ("Kyushu", 32.5, 130.8, 120, 67), ("Kyoto", 35.0, 135.8, 127, 73), ("Tokyo", 35.7, 139.7, 133, 73),
    ("Aomori", 41.0, 140.9, 130, 83), ("Sapporo", 43.1, 141.3, 132, 88), ("Sakhalin north", 54.4, 142.8, 127, 97),
    ("Karakorum", 47.2, 102.8, 101, 90), ("Lhasa", 29.7, 91.1, 92, 67), ("Chengdu", 30.7, 104.1, 100, 69),
    # --- Siberia ---
    ("Kamchatka south", 50.9, 156.7, 141, 92), ("Kamchatka north", 58.0, 160.0, 144, 99),
    ("Magadan", 59.6, 150.8, 136, 101), ("Okhotsk", 59.4, 143.2, 128, 101), ("Cape Dezhnev", 66.1, -169.7, 152, 105),
    ("Cape Chelyuskin", 77.7, 104.3, 103, 112), ("Lena Delta", 72.5, 127.0, 110, 108), ("Lake Baikal", 53.5, 107.5, 100, 94),
    ("Ob mouth", 66.5, 69.0, 74, 104), ("Yakutsk", 62.0, 129.7, 114, 101),
    # --- Islands of Southeast Asia and Australia ---
    ("Luzon north", 18.5, 121.0, 116, 54), ("Manila", 14.6, 121.0, 117, 51), ("Davao", 7.1, 125.6, 120, 45),
    ("Borneo north", 7.0, 116.7, 114, 43), ("Pontianak", 0.0, 109.3, 108, 38), ("Banjarmasin", -3.3, 114.6, 110, 34),
    ("Makassar", -5.1, 119.4, 117, 34), ("Banda Aceh", 5.5, 95.3, 96, 41), ("Lampung", -5.5, 105.3, 103, 32),
    ("Jakarta", -6.2, 106.8, 106, 33), ("Surabaya", -7.2, 112.7, 110, 30), ("Timor", -9.0, 125.0, 116, 30),
    ("Sorong", -0.9, 131.3, 123, 40), ("Port Moresby", -9.5, 147.2, 135, 36), ("Darwin", -12.5, 130.8, 122, 29),
    ("Cape York", -10.7, 142.5, 130, 31), ("Karumba", -17.5, 140.8, 128, 26), ("Cairns", -16.9, 145.8, 133, 26),
    ("Brisbane", -27.5, 153.0, 138, 18), ("Sydney", -33.9, 151.2, 135, 11), ("Melbourne", -37.8, 145.0, 131, 9),
    ("Adelaide", -34.9, 138.6, 128, 13), ("Perth", -32.0, 115.9, 114, 13), ("North West Cape", -21.8, 114.2, 111, 20),
    ("Broome", -18.0, 122.2, 115, 25), ("Uluru", -25.3, 131.0, 124, 20), ("Hobart", -42.9, 147.3, 132, 4),
    # --- Indian Ocean ---
    ("Maldives", 4.0, 73.0, 78, 38), ("Kerguelen", -49.3, 69.3, 74, 12), ("Mauritius", -20.2, 57.5, 65, 21),
    ("Seychelles", -4.7, 55.5, 62, 33),
]

_LEFT_EDGE = -30.0   # the map starts between Greenland and Iceland
_LAT_WEIGHT = 1.35   # a degree of latitude covers more tiles than one of longitude


def _flat(lat, lon):
    lon = np.where(np.asarray(lon, float) < _LEFT_EDGE, np.asarray(lon, float) + 360, lon)
    return np.stack([np.asarray(lon, float), np.asarray(lat, float) * _LAT_WEIGHT], axis=-1)


def _kernel(a, b):
    r2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return 0.5 * r2 * np.log(np.maximum(r2, 1e-12))


class Projection:
    """A thin-plate spline through the landmarks, slightly smoothed."""

    def __init__(self, landmarks=LANDMARKS, smoothing=60.0):
        self.points = _flat([p[1] for p in landmarks], [p[2] for p in landmarks])
        targets = np.array([[p[3] + 0.5 * (p[4] & 1), p[4]] for p in landmarks], float)
        n = len(landmarks)
        side = np.hstack([np.ones((n, 1)), self.points])
        system = np.zeros((n + 3, n + 3))
        system[:n, :n] = _kernel(self.points, self.points) + smoothing * np.eye(n)
        system[:n, n:] = side
        system[n:, :n] = side.T
        self.weights = np.linalg.solve(system, np.vstack([targets, np.zeros((3, 2))]))

    def exact(self, lat, lon):
        point = np.atleast_2d(_flat(lat, lon))
        basis = np.hstack([_kernel(point, self.points), np.ones((len(point), 1)), point])
        return (basis @ self.weights)[0]

    def tile(self, grid, lat, lon):
        x, y = self.exact(lat, lon)
        row = int(min(grid.height - 1, max(0, round(y))))
        return int(round(x - 0.5 * (row & 1))) % grid.width, row


def check(landmarks=LANDMARKS):
    """How far each landmark lands from its tile when the surface is fitted without it."""
    result = []
    for i, (name, lat, lon, x, y) in enumerate(landmarks):
        px, py = Projection(landmarks[:i] + landmarks[i + 1:]).exact(lat, lon)
        result.append((float(np.hypot(px - x - 0.5 * (y & 1), py - y)), name, round(float(px), 1), round(float(py), 1), x, y))
    return sorted(result, reverse=True)
