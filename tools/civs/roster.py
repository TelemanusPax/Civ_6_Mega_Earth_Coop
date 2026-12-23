"""The 33 civilizations and 29 city-states of the 1750s-1890s roster (docs/civ_plan/roster_v2): names, leaders, cities.

Everything here is text and choice of the game's own building style and music. Nothing gives a civilization
a bonus. tools/build_civs.py turns this file into mods/MegaEarthCivs. The start tiles are in
tools/mapbuilder/starts_larger.py, the colors and pictures in tools/civs/art.py.

Civ(key, name, adjective, full name, leader key, leader name, sex, people, buildings, music, capital, cities)
  people     the look of citizens and units (ETHNICITY_...)
  buildings  a civilization of the game whose building style and unit clothing fits
  music      a civilization of the game whose music plays
"""
import collections

Civ = collections.namedtuple("Civ", "key name adjective full leader_key leader sex people buildings music cities about")


def cities(text):
    return [c.strip() for c in text.replace("\n", " ").split(",")]


CIVS = [
    Civ("BRITAIN", "Britain", "British", "British Empire", "VICTORIA", "Victoria", "Female", "EURO", "ENGLAND", "England", cities("""
        London, Edinburgh, Manchester, Bristol, Glasgow, Dublin, Birmingham, Liverpool, Newcastle, Cardiff, Leeds, Portsmouth,
        Plymouth, Sheffield, Belfast, Aberdeen, Norwich, Nottingham, Hull, Southampton, Inverness, Swansea, York, Cork, Dover,
        Halifax, Gibraltar, Bombay, Cape Town, Melbourne"""),
        "Steam, coal and the Royal Navy carry a small island's rule around the world."),
    Civ("FRANCE", "France", "French", "French Empire", "NAPOLEON", "Napoleon", "Male", "EURO", "FRANCE", "France", cities("""
        Paris, Lyon, Bordeaux, Marseille, Nantes, Toulouse, Lille, Strasbourg, Rouen, Orléans, Brest, Dijon, Rennes, Toulon,
        Grenoble, Reims, Le Havre, Montpellier, Limoges, Clermont, Ajaccio, Nancy, Metz, Tours, Bayonne, Calais, Avignon,
        Algiers, Saint-Louis, Cayenne"""),
        "From the Revolution rises an emperor whose Grande Armée marches across a continent."),
    Civ("SPAIN", "Spain", "Spanish", "Kingdom of Spain", "PIZARRO", "Francisco Pizarro", "Male", "MEDIT", "SPAIN", "Spain", cities("""
        Madrid, Barcelona, Sevilla, Valencia, Zaragoza, Cádiz, Bilbao, Málaga, La Coruña, Granada, Valladolid, Murcia, Burgos,
        Salamanca, Palma, Cartagena, Oviedo, Badajoz, Toledo, Córdoba, Pamplona, Santander, Almería, Vigo, León, Ceuta, Las Palmas,
        La Habana, San Juan, Santiago"""),
        "A captain and fewer than two hundred men topple an empire, and silver fleets cross the ocean."),
    Civ("PRUSSIA", "Prussia", "Prussian", "Kingdom of Prussia", "FREDERICK", "Frederick the Great", "Male", "EURO", "GERMANY", "Germany", cities("""
        Berlin, Potsdam, Königsberg, Breslau, Magdeburg, Stettin, Danzig, Köln, Posen, Halle, Düsseldorf, Münster, Erfurt,
        Frankfurt an der Oder, Koblenz, Memel, Elbing, Küstrin, Kiel, Hannover, Bromberg, Görlitz, Stralsund, Minden, Thorn,
        Essen, Dortmund, Aachen, Tilsit, Cottbus"""),
        "A flute-playing king and the best drilled army of Europe turn a poor land into a great power."),
    Civ("AUSTRIA_HUNGARY", "Austria-Hungary", "Austro-Hungarian", "Austro-Hungarian Empire", "MARIA_THERESA", "Maria Theresa", "Female", "EURO", "HUNGARY", "Hungary", cities("""
        Wien, Budapest, Prag, Triest, Graz, Lemberg, Pressburg, Krakau, Salzburg, Innsbruck, Linz, Brünn, Laibach, Agram,
        Temesvár, Debrecen, Szeged, Pécs, Klausenburg, Czernowitz, Olmütz, Fiume, Pola, Sarajevo, Klagenfurt, Miskolc,
        Pilsen, Hermannstadt, Ragusa, Spalato"""),
        "A young queen draws her sword on the coronation hill and keeps her crowns against half of Europe."),
    Civ("RUSSIA", "Russia", "Russian", "Russian Empire", "CATHERINE", "Catherine the Great", "Female", "EURO", "RUSSIA", "Russia", cities("""
        Moscow, Saint Petersburg, Kiev, Kazan, Odessa, Yekaterinburg, Nizhny Novgorod, Smolensk, Astrakhan, Arkhangelsk, Sevastopol,
        Tobolsk, Minsk, Orenburg, Tula, Voronezh, Riga, Samara, Tomsk, Irkutsk, Yakutsk, Okhotsk, Perm, Rostov, Pskov, Tver,
        Omsk, Vladivostok, Petropavlovsk, Yekaterinodar"""),
        "A princess from a small German town makes herself the empress of the largest land on earth."),
    Civ("OTTOMANS", "Ottomans", "Ottoman", "Ottoman Empire", "SELIM", "Selim III", "Male", "MEDIT", "OTTOMAN", "Ottoman", cities("""
        Istanbul, Edirne, Bursa, Izmir, Selanik, Ankara, Konya, Trabzon, Erzurum, Aleppo, Damascus, Baghdad, Sofia, Üsküp,
        Adana, Kayseri, Sivas, Beirut, Mosul, Basra, Belgrade, Bosnasaray, Varna, Yanya, Diyarbakir, Antalya, Samsun, Van,
        Tripoli, Benghazi"""),
        "A sultan who writes music raises a new army to hold together an empire on three continents."),
    Civ("SOKOTO", "Sokoto", "Sokoto", "Sokoto Caliphate", "USMAN", "Usman dan Fodio", "Male", "AFRICAN", "MALI", "Mali", cities("""
        Sokoto, Kano, Katsina, Gwandu, Zaria, Gobir, Bauchi, Wurno, Daura, Yola, Ilorin, Bida, Gombe, Hadejia, Kontagora, Degel,
        Gusau, Zamfara, Kazaure, Misau, Jama'are, Keffi, Lafia, Muri, Nasarawa, Birnin Kebbi, Argungu, Say, Ngaoundéré, Maroua"""),
        "A scholar's sermons grow into a movement, and the movement into the largest state of West Africa."),
    Civ("ASHANTI", "Ashanti", "Ashanti", "Ashanti Empire", "OSEI_BONSU", "Osei Bonsu", "Male", "AFRICAN", "KONGO", "Kongo", cities("""
        Kumasi, Dwaben, Mampong, Bekwai, Kokofu, Nsuta, Obuasi, Salaga, Kintampo, Bonwire, Ejisu, Tafo, Techiman, Sunyani, Wenchi,
        Begoro, Bondoukou, Yendi, Atebubu, Offinso, Akropong, Elmina, Assin, Denkyira, Sefwi, Kete Krachi, Gyaman, Akyem,
        Anomabu, Tamale"""),
        "Gold, great roads and the spirit of the Golden Stool bind the nations of the forest together."),
    Civ("ETHIOPIA", "Ethiopia", "Ethiopian", "Ethiopian Empire", "MENELIK", "Menelik II", "Male", "AFRICAN", "ETHIOPIA", "Ethiopia", cities("""
        Addis Ababa, Gondar, Aksum, Harar, Ankober, Adwa, Lalibela, Mekelle, Dessie, Debre Markos, Jimma, Debre Tabor, Magdala,
        Adigrat, Entoto, Gore, Dire Dawa, Bahir Dar, Nekemte, Debre Berhan, Asmara, Metemma, Bonga, Arba Minch, Awash, Goba,
        Sokota, Adi Ugri, Woldia, Jijiga"""),
        "In the highlands an emperor unites his princes and throws back a European army at Adwa."),
    Civ("ZANZIBAR", "Zanzibar", "Zanzibari", "Sultanate of Zanzibar", "SAID", "Said bin Sultan", "Male", "MEDIT", "ARABIA", "Arabia", cities("""
        Zanzibar, Mombasa, Kilwa, Lamu, Bagamoyo, Malindi, Pemba, Tabora, Ujiji, Dar es Salaam, Pangani, Tanga, Lindi, Mogadishu,
        Brava, Merka, Pate, Kismayo, Mikindani, Mafia, Saadani, Voi, Mwanza, Kondoa, Barawa, Mpwapwa, Songea, Taveta, Kota Kota,
        Kasongo"""),
        "Dhows ride the monsoon to an island of cloves that rules the trade of a whole coast."),
    Civ("LUNDA", "Lunda", "Lunda", "Lunda Empire", "MWATA_YAMVO", "Nawej II", "Male", "AFRICAN", "KONGO", "Kongo", cities("""
        Musumba, Kazembe, Kapanga, Bunkeya, Kinguri, Cassange, Kalagne, Mutombo Mukulu, Kisenge, Sandoa, Dilolo, Kahemba, Luena,
        Saurimo, Mwinilunga, Kabompo, Kolwezi, Lubumbashi, Kasaji, Tshikapa, Luiza, Kaniama, Kabongo, Solwezi, Lealui, Cazombo,
        Mansa, Pweto, Kamina, Likasi"""),
        "Tribute of copper, salt and ivory flows across the savanna to the lord of the lukano bracelet."),
    Civ("ZULU", "Zulu", "Zulu", "Zulu Kingdom", "SHAKA", "Shaka", "Male", "AFRICAN", "ZULU", "Zulu", cities("""
        kwaBulawayo, kwaDukuza, uMgungundlovu, oNdini, Nobamba, Isandlwana, Hlobane, Eshowe, Nongoma, Mbelebeleni, Gingindlovu,
        Nkandla, Hluhluwe, Empangeni, Mtubatuba, Babanango, Melmoth, Utrecht, Msinga, Weenen, Ladysmith, Newcastle, Pongola,
        Jozini, Ixopo, Mkuze, Dundee, Umzinto, Kokstad, Estcourt"""),
        "A young chief changes the spear, the shield and the regiment, and with them southern Africa."),
    Civ("PERSIA", "Persia", "Persian", "Qajar Empire", "NASER_AL_DIN", "Naser al-Din Shah", "Male", "MEDIT", "PERSIA", "Persia", cities("""
        Tehran, Isfahan, Tabriz, Shiraz, Mashhad, Kerman, Yazd, Qom, Hamadan, Kashan, Rasht, Kermanshah, Bushehr, Qazvin, Astarabad,
        Bandar Abbas, Urmia, Ardabil, Sari, Birjand, Nishapur, Zanjan, Khorramabad, Dezful, Lar, Zahedan, Semnan, Sabzevar,
        Mohammerah, Barforush"""),
        "Behind mirrored halls the shah plays Russia and Britain against each other for half a century."),
    Civ("DURRANI", "Durrani Empire", "Durrani", "Durrani Empire", "DOST_MOHAMMAD", "Dost Mohammad Khan", "Male", "MEDIT", "PERSIA", "Persia", cities("""
        Kandahar, Kabul, Herat, Peshawar, Ghazni, Balkh, Jalalabad, Quetta, Multan, Kunduz, Farah, Maymana, Bamyan, Mazar-i-Sharif,
        Kohat, Bannu, Kalat, Zaranj, Lashkar Gah, Gardez, Charikar, Taloqan, Faizabad, Dera Ismail Khan, Chitral, Swat, Zhob,
        Sibi, Khost, Andkhoy"""),
        "Driven out of Kabul by a foreign army, the emir comes back and unites the land between two empires."),
    Civ("MUGHAL", "Mughal Empire", "Mughal", "Mughal Empire", "SHAH_ALAM", "Shah Alam II", "Male", "ASIAN", "INDIA", "India", cities("""
        Shahjahanabad, Agra, Fatehpur Sikri, Allahabad, Ajmer, Amritsar, Srinagar, Lucknow, Sirhind, Jaipur, Bareilly,
        Meerut, Aligarh, Panipat, Sialkot, Moradabad, Kanpur, Mathura, Jodhpur, Bikaner, Bharatpur, Faizabad, Jaunpur, Ambala,
        Hisar, Udaipur, Jammu, Gwalior, Banaras, Rohtak"""),
        "The Peacock Throne is gone, yet every prince of India still asks its emperor for his title."),
    Civ("MARATHAS", "Marathas", "Maratha", "Maratha Confederacy", "SHIVAJI", "Shivaji", "Male", "ASIAN", "INDIA", "India", cities("""
        Pune, Satara, Nagpur, Indore, Kolhapur, Baroda, Ujjain, Raigad, Nashik, Thane, Ahmadnagar, Solapur, Jhansi, Dewas,
        Sangli, Miraj, Ratnagiri, Belgaum, Dhar, Aurangabad, Burhanpur, Surat, Amravati, Sinhagad, Panhala, Bassein, Akola,
        Jalgaon, Wardha, Thanjavur"""),
        "From the hill forts of the Deccan light horsemen ride as far as Delhi and the Indus."),
    Civ("BENGAL", "Bengal", "Bengali", "Nawabate of Bengal", "SIRAJ", "Siraj ud-Daulah", "Male", "ASIAN", "INDIA", "India", cities("""
        Murshidabad, Dhaka, Patna, Calcutta, Hooghly, Chittagong, Cuttack, Sonargaon, Rajmahal, Burdwan, Munger, Plassey, Sylhet,
        Rangpur, Malda, Krishnanagar, Jessore, Khulna, Barisal, Bishnupur, Gaya, Darbhanga, Balasore, Midnapore, Comilla,
        Dinajpur, Bogra, Purnia, Mymensingh, Guwahati"""),
        "Muslin finer than air makes the river delta the richest province of the world."),
    Civ("KAZAKHS", "Kazakhs", "Kazakh", "Kazakh Khanate", "ABLAI", "Ablai Khan", "Male", "ASIAN", "KAZAKH", "Scythia", cities("""
        Turkistan, Kokshetau, Semey, Aulie-Ata, Akmola, Sauran, Oral, Taraz, Karkaraly, Syganak, Ayaguz, Verny, Shymkent, Kostanay,
        Aktobe, Zaysan, Ak-Mechet, Kapal, Atyrau, Mangyshlak, Otrar, Bayanaul, Petropavl, Atbasar, Irgiz, Ulytau, Zhezkazgan,
        Lepsi, Aralsk, Suzak"""),
        "Between the tsar and the dragon throne a khan keeps the three hordes and their herds free."),
    Civ("QING", "Qing China", "Qing", "Great Qing", "QIANLONG", "Qianlong", "Male", "ASIAN", "CHINA", "China", cities("""
        Beijing, Kaifeng, Jinan, Nanjing, Xi'an, Wuchang, Suzhou, Hangzhou, Tianjin, Guangzhou, Chengdu, Mukden, Taiyuan, Fuzhou,
        Changsha, Lanzhou, Nanchang, Chongqing, Shanghai, Chengde, Yangzhou, Luoyang, Guilin, Xiamen, Kunming, Jilin, Guiyang,
        Ningbo, Dihua, Yili"""),
        "The poet emperor of the Eight Banners rules a third of mankind and doubles its lands."),
    Civ("JAPAN", "Japan", "Japanese", "Empire of Japan", "MEIJI", "Meiji", "Male", "ASIAN", "JAPAN", "Japan", cities("""
        Tokyo, Kyoto, Osaka, Nagasaki, Sapporo, Yokohama, Hakodate, Sendai, Kagoshima, Nagoya, Hiroshima, Kanazawa, Niigata,
        Kobe, Fukuoka, Kumamoto, Yokosuka, Kure, Sasebo, Aomori, Nara, Kochi, Matsuyama, Okayama, Morioka, Shizuoka, Akita,
        Aizu, Matsue, Naha"""),
        "In one lifetime the land of the samurai lays rails, casts steel and joins the great powers."),
    Civ("VIETNAM", "Vietnam", "Vietnamese", "Empire of Vietnam", "GIA_LONG", "Gia Long", "Male", "ASIAN", "VIETNAM", "Vietnam", cities("""
        Gia Định, Huế, Hanoi, Quy Nhơn, Hội An, Đà Nẵng, Vinh, Hải Phòng, Nam Định, Thanh Hóa, Biên Hòa, Mỹ Tho, Hà Tiên, Nha Trang,
        Lạng Sơn, Bắc Ninh, Ninh Bình, Vĩnh Long, Châu Đốc, Đồng Hới, Quảng Ngãi, Phan Thiết, Hưng Yên, Cao Bằng, Sơn Tây,
        Tuyên Quang, Cần Thơ, Sa Đéc, Phan Rang, Lào Cai"""),
        "After thirty years of war one emperor joins north and south and gives the land its name."),
    Civ("JAVA", "Java", "Javanese", "Mataram of Java", "DIPONEGORO", "Diponegoro", "Male", "ASIAN", "INDONESIA", "Indonesia", cities("""
        Yogyakarta, Surakarta, Semarang, Surabaya, Batavia, Cirebon, Madiun, Magelang, Malang, Kediri, Banten, Demak, Pekalongan,
        Tuban, Gresik, Bandung, Tegal, Kudus, Jepara, Rembang, Blitar, Pasuruan, Banyuwangi, Bogor, Ponorogo, Tegalrejo,
        Sumenep, Palembang, Banjarmasin, Makassar"""),
        "A prince leaves the court, puts on a pilgrim's white robe and calls his island to rise."),
    Civ("MAORI", "Māori", "Māori", "Kīngitanga", "TAWHIAO", "Tāwhiao", "Male", "ASIAN", "MAORI", "Maori", cities("""
        Ngāruawāhia, Kāwhia, Ōrākau, Rotorua, Taupō, Whatiwhatihoe, Tauranga, Ōtaki, Parihaka, Whanganui, Kaiapoi, Rangiriri,
        Te Kūiti, Whakatāne, Maungatautari, Waitangi, Kororāreka, Tūranga, Ōpōtiki, Whāingaroa, Heretaunga, Waitara, Ōhinemutu,
        Ruapekapeka, Hokianga, Kaikōura, Murihiku, Arahura, Wharekauri, Aotea"""),
        "A king and prophet leads his people through war into their own country and out again."),
    Civ("TLINGIT", "Tlingit", "Tlingit", "Tlingit Nation", "KALYAAN", "K'alyaan", "Male", "SOUTHAM", "CREE", "Cree", cities("""
        Sheet'ká, Xutsnoowú, Klukwan, Yakutat, Deishú, Kéex', Dzántik'i Héeni, Wrangell, Hoonah, Taku, Shgagwéi, Kake, Kuiu, Klawock,
        Tongass, Sumdum, Hinyaa, Stikine, Auke, Chilkat, Alsek, Dry Bay, Teslin, Atlin, Tagish, Carcross, Haines, Ketchikan,
        Metlakatla, Kasaan"""),
        "Behind walls of spruce logs the warriors of the Raven helmet stand against the tsar's cannon."),
    Civ("LAKOTA", "Lakota", "Lakota", "Lakota Nation", "SITTING_BULL", "Sitting Bull", "Male", "SOUTHAM", "CREE", "Cree", cities("""
        Pahá Sápa, Mnilúzahaŋ, Pine Ridge, Standing Rock, Bear Butte, Rosebud, Cheyenne River, Greasy Grass, Wounded Knee, Oglála,
        Sičháŋğu, Húŋkpapȟa, Mnikȟówožu, Slim Buttes, Powder River, Grand River, Fort Yates, White Clay, Killdeer, Itázipčho,
        Oóhenuŋpa, Sihásapa, Red Cloud, Crow Creek, Lower Brule, Moreau, Cannonball, Badlands, Tongue River, Bighorn"""),
        "The bison plains answer to no army while Tȟatȟáŋka Íyotake's camp circle stands."),
    Civ("COMANCHE", "Comanche", "Comanche", "Comanchería", "QUANAH", "Quanah Parker", "Male", "SOUTHAM", "CREE", "Cree", cities("""
        Palo Duro, Medicine Bluff, Pease River, Quitaque, Adobe Walls, Blanco Canyon, Cache Creek, Santa Anna's Camp, Double Mountain,
        Enchanted Rock, Big Spring, Llano, Antelope Hills, Wichita Falls, Yamparika, Kwahadi, Penateka, Kotsoteka, Nokoni,
        Star House, Mustang Springs, Tule Canyon, Cedar Lake, Canadian River, Yellow House, Mushaway, San Saba, Pecos, Cimarron,
        Red River"""),
        "The finest riders of the continent rule the southern plains by horse, trade and raid."),
    Civ("UNITED_STATES", "United States", "American", "United States of America", "WASHINGTON", "George Washington", "Male", "EURO", "AMERICA", "America", cities("""
        Washington, New York, Philadelphia, Boston, Baltimore, Charleston, Chicago, New Orleans, Pittsburgh, Richmond, Cincinnati,
        St. Louis, Savannah, San Francisco, Cleveland, Buffalo, Detroit, Louisville, Atlanta, Providence, Milwaukee, Nashville,
        Norfolk, Minneapolis, Omaha, Denver, Kansas City, Portland, Memphis, Albany"""),
        "Farmers with muskets win a republic, and railroads carry it to the other ocean."),
    Civ("MEXICO", "Mexico", "Mexican", "United Mexican States", "AGUSTIN", "Agustín de Iturbide", "Male", "SOUTHAM", "GRAN_COLOMBIA", "GranColumbia", cities("""
        Ciudad de México, Puebla, Guadalajara, Veracruz, Monterrey, Oaxaca, Querétaro, San Luis Potosí, Mérida, Chihuahua, Zacatecas,
        Guanajuato, Tampico, Acapulco, Morelia, Durango, Saltillo, Mazatlán, Hermosillo, Campeche, Toluca, Culiacán, Aguascalientes,
        Colima, Tepic, Matamoros, La Paz, Guaymas, Villahermosa, San Cristóbal"""),
        "Three guarantees unite old enemies, and a colony of three centuries becomes an empire of its own."),
    Civ("GRAN_COLOMBIA", "Gran Colombia", "Gran Colombian", "Republic of Colombia", "BOLIVAR", "Simón Bolívar", "Male", "SOUTHAM", "GRAN_COLOMBIA", "GranColumbia", cities("""
        Bogotá, Caracas, Quito, Cartagena, Guayaquil, Maracaibo, Panamá, Popayán, Angostura, Medellín, Valencia, Cuenca, Santa Marta,
        Cali, Barinas, Cumaná, Tunja, Pasto, Mérida, Barcelona, Neiva, Cúcuta, Loja, Socorro, Barquisimeto, Riohacha, Mompox,
        Trujillo, Quibdó, Coro"""),
        "The Liberator crosses the frozen Andes to free five nations and dreams of making them one."),
    Civ("PERU", "Peru", "Peruvian", "Peru-Bolivian Confederation", "SANTA_CRUZ", "Andrés de Santa Cruz", "Male", "SOUTHAM", "GRAN_COLOMBIA", "GranColumbia", cities("""
        Lima, Cusco, Arequipa, La Paz, Trujillo, Potosí, Sucre, Puno, Callao, Ayacucho, Huancayo, Tacna, Iquitos, Cochabamba,
        Cajamarca, Oruro, Arica, Huancavelica, Piura, Santa Cruz de la Sierra, Tarija, Iquique, Chiclayo, Huaraz, Moquegua, Cobija,
        Ica, Huánuco, Tarma, Trinidad"""),
        "A marshal with Inca blood joins the two Perus under one flag, high in the silver mountains."),
    Civ("BRAZIL", "Brazil", "Brazilian", "Empire of Brazil", "PEDRO_II", "Pedro II", "Male", "SOUTHAM", "BRAZIL", "Brazil", cities("""
        Rio de Janeiro, São Paulo, Salvador, Ouro Preto, Porto Alegre, Recife, Curitiba, Belém, Manaus, Petrópolis, São Luís,
        Fortaleza, Goiás, Cuiabá, Vitória, Santos, Natal, Maceió, Desterro, Campinas, Diamantina, Aracaju, Teresina, João Pessoa,
        Pelotas, Corumbá, Uberaba, Juiz de Fora, Santarém, Rio Branco"""),
        "The scholar emperor watches the stars while coffee and rails open the forest."),
    Civ("MAPUCHE", "Mapuche", "Mapuche", "Confederation of Salinas Grandes", "CALFUCURA", "Calfucurá", "Male", "SOUTHAM", "MAPUCHE", "Mapuche", cities("""
        Ngulumapu, Salinas Grandes, Tucapel, Purén, Lumaco, Carhué, Leuvucó, Boroa, Maquehue, Arauco, Trapalanda, Chilihué, Ragko,
        Kütralko, Puelmapu, Lafkenmapu, Willimapu, Pewenmapu, Chillimapu, Neuquén, Aluminé, Lonquimay, Panguipulli, Pilmaiquén,
        Guaminí, Trarilonko, Choele Choel, Rucachoroy, Huinganco, Queule"""),
        "Three hundred years after the conquistadors the horsemen of the pampas still take, not pay, tribute."),
]

# key, name, culture, category, the game's city-state whose suzerain bonus it has
CITY_STATES = [
    ("STOCKHOLM", "Stockholm", "Sweden", "SCIENTIFIC", "GENEVA"),
    ("ROMA", "Rome", "Italy", "RELIGIOUS", "YEREVAN"),
    ("MARRAKESH", "Marrakesh", "Morocco", "SCIENTIFIC", "FEZ"),
    ("OMDURMAN", "Omdurman", "Mahdist Sudan", "RELIGIOUS", "JERUSALEM"),
    ("BISSANDUGU", "Bissandugu", "Wassoulou", "MILITARISTIC", "PRESLAV"),
    ("MENGO", "Mengo", "Buganda", "CULTURAL", "KUMASI"),
    ("PRETORIA", "Pretoria", "Boer republics", "INDUSTRIAL", "MEXICO_CITY"),
    ("MASQAT", "Muscat", "Oman", "TRADE", "ZANZIBAR"),
    ("KATHMANDU", "Kathmandu", "Gorkha Nepal", "MILITARISTIC", "VALLETTA"),
    ("LHASA", "Lhasa", "Tibet", "RELIGIOUS", "KANDY"),
    ("SRIRANGAPATNA", "Srirangapatna", "Mysore", "INDUSTRIAL", "HONG_KONG"),
    ("AVA", "Ava", "Burma", "RELIGIOUS", "LA_VENTA"),
    ("KUTARAJA", "Kutaraja", "Aceh", "TRADE", "JAKARTA"),
    ("MAYNILA", "Manila", "Philippines", "TRADE", "ANTIOCH"),
    ("SYDNEY", "Sydney", "New South Wales", "INDUSTRIAL", "CARDIFF"),
    ("BYTOWN", "Ottawa", "Canada", "INDUSTRIAL", "BRUSSELS"),
    ("NEW_ECHOTA", "New Echota", "Cherokee", "SCIENTIFIC", "HATTUSA"),
    ("CAP_HAITIEN", "Cap-Haïtien", "Haiti", "MILITARISTIC", "AKKAD"),
    ("ASUNCION", "Asunción", "Paraguay", "SCIENTIFIC", "BOLOGNA"),
    ("CAIRO", "Cairo", "Egypt", "SCIENTIFIC", "BABYLON"),
    ("LISBOA", "Lisbon", "Portugal", "TRADE", "LISBON"),
    ("GHARDAIA", "Ghardaïa", "Berbers", "TRADE", "MOHENJO_DARO"),
    ("GEORGETOWN", "Georgetown", "Guyana", "INDUSTRIAL", "BUENOS_AIRES"),
    ("HANSEONG", "Hanseong", "Joseon", "CULTURAL", "VILNIUS"),
    ("LAHORE", "Lahore", "Sikhs", "MILITARISTIC", "NGAZARGAMU"),
    ("ANTANANARIVO", "Antananarivo", "Merina", "CULTURAL", "RAPA_NUI"),
    ("DIRIYAH", "Diriyah", "Emirate of Najd", "RELIGIOUS", "NAZCA"),
    ("HONOLULU", "Honolulu", "Hawaii", "MILITARISTIC", "KABUL"),
    ("REYKJAVIK", "Reykjavík", "Iceland", "CULTURAL", "NAN_MADOL"),
]
