"""Contact sheets of the headgear of Africa, indigenous and rural America and Oceania on heads of these peoples.
python look.py samples/headgear_3.py --views=-32:7 --size 1600x1300 --arg page=0     (pages 0..3; --arg only="war_bonnet clan_helmet|animal='wolf'|visor=True" --arg cols=2 --arg who=sioux for single ones)"""
from kit import headgear

ALL = [("zulu", "zulu zulu_ring zulu_veteran zulu_chief zulu_ostrich zulu_rebel basotho_ostrich ngoni mokorotlo"),
       ("ethiopian", "lion_mane zabagna ethiopian_horn oromo shash"),
       ("akan", "ashanti asafo ashanti_scout swordbearer ashanti_helmet akan_cap malafa dozo"),
       ("lunda", "mpu mpu_flat lunda cibangula chokwe kongo_feathers ovimbundu ruga_ruga straw_cloth yeke_hat"),
       ("sioux", "war_bonnet war_bonnet_trailer war_bonnet_double war_bonnet_rider horned_bonnet buffalo_horns eagle_feather eagle_feathers feather_slant feather_drop feather_band roach roach_dark otter_cap fur_cap coonskin beaver_cap wolf_scout"),
       ("tlingit", "spruce_hat spruce_hat_plain potlatch_hat whaler_hat frontlet raven_helmet eagle_helmet wolf_helmet bear_helmet orca_helmet face_helmet clan_helmet|visor=True"),
       ("maori", "maori_feathers maori_comb maori_topknot maori_white maori_band white_feather"),
       ("quechua", "chullo montera andean_hat inca_crown chasqui inca_helmet tlaxcala feather_crown montonero_hat"),
       ("mapuche", "trarilonko mapuche_band mapuche_red mapuche_feathers mapuche_helmet huaso_hat chupalla"),
       ("iberian", "gaucho_hat gaucho_scarf panza_burro llanero_hat llanero_straw jipijapa corrosca bandeirante_hat jagunco cangaceiro")]
SHOW = dict(ground="none")


def build(page=0, only="", per=24, cols=6, turn=0, az=-32, el=7, who="sioux"):
    return headgear.contact([(who, only)] if only else ALL, int(page), int(per), int(cols), float(az), float(el), dx=4.0, dz=5.4, turn=float(turn))
