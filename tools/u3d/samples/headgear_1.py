"""Contact sheets of the headgear of China, Japan, Korea, Vietnam, Java and the Philippines on heads of these peoples.
python look.py samples/headgear_1.py --views=-32:7 --size 1600x1300 --arg page=0     (pages 0..2; --arg only="kabuto kabuto|mask=True" --arg cols=2 for single ones)"""
from kit import headgear

ALL = [("han chinese", "qing_summer qing_straw qing_winter qing_winter_fur qing_winter_red qing_helmet qing_helmet_white qing_helmet_blue douli douli_wide boxer qing_wrap towel skullcap tiger_hood new_army_cap field_cap eighth_route mao_cap red_army_cap"),
       ("mongol", "mongol"),
       ("korean", "jeonrip gat korean_helmet korean_topknot korean_white_band paeraengi"),
       ("japanese", "kabuto kabuto|mask=True kabuto_zunari kabuto_hoshi kabuto_momonari kabuto_eboshi kabuto_antlers kabuto_horns jingasa jingasa_flat jingasa_point sandogasa sugegasa amigasa hachimaki hachigane tenugui zukin bokuzukin "
                    "padded_hood nirayama shaguma shaguma_white shaguma_black meiji_cap ija_cap ija_field_cap ija_tropical"),
       ("vietnamese", "non_la non_dau non_wide salacco khan khan_ran tonkinese tiger_official mu_coi mu_nan mu_tai_beo viet_minh_cap"),
       ("javanese", "blangkon iket tanjak kuluk kuluk_white wirabraja java_white java_officer_hat peci peta_cap pemuda_band salakot")]
SHOW = dict(ground="none")


def build(page=0, only="", per=28, cols=7, turn=0, az=-32, el=7, who="japanese"):
    return headgear.contact([(who, only)] if only else ALL, int(page), int(per), int(cols), float(az), float(el), turn=float(turn))
