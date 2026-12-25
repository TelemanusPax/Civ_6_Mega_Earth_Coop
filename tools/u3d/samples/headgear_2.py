"""Contact sheets of turbans, caps and helmets of the Middle East, Central and South Asia and the caps of Muslim Africa on heads of these peoples.
python look.py samples/headgear_2.py --views=-32:7 --size 1600x1300 --arg page=0     (pages 0..2; --arg only="turban|style='sikh'" --arg cols=2 --arg who=punjabi for single ones)"""
from kit import headgear

ALL = [("turkish", "ottoman ottoman_small bashi_bazouk kurdish kavuk janissary solak sikke sikke_destar felt_tall fez tarbush fez_soft fez_khaki fez_wrapped nizam fez_tall_dark kalpak kalpak_officer kabalak turban_helmet chichak"),
       ("persian", "persian tofangchi qizilbash naderi kolah qajar qajar_short qajar_tall pahlavi kulah_khud"),
       ("omani", "omani baluchi keffiyeh swahili kofia kofia_tall"),
       ("kazakh", "tymak tymak_up ushanka_kazakh borik felt_kalpak kazakh_felt kazakh_cone telpek tubeteika batyr papakha"),
       ("pashtun", "afghan afghan_dark pathan kullah durrani_lambskin durrani_helmet pakol karakul_round"),
       ("punjabi", "mughal mughal_plain rajput rajput_court maratha pagdi sikh sikh_army bengali fakir sepoy turban|style='flat' topi indian_topi pillbox gandhi_cap karakul top sikh_top deccan_top rajput_top indian_padded"),
       ("hausa", "hausa hausa|down=True dogarai tuareg fez_askari chechia force_publique gobi padded_helmet")]
SHOW = dict(ground="none")


def build(page=0, only="", per=30, cols=6, turn=0, az=-32, el=7, who="turkish"):
    return headgear.contact([(who, only)] if only else ALL, int(page), int(per), int(cols), float(az), float(el), turn=float(turn))
