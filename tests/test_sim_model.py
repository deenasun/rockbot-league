from rockbot_core.field import CORNER_TAG_IDS, DEFENDER_TAG_ID, ROBOT_TAG_ID
from rockbot_core.sim.model import ASSETS, MODEL_PATH, model_xml


def test_the_committed_model_matches_its_builder():
    assert MODEL_PATH.read_text() == model_xml(), "run: uv run python -m rockbot_core.sim.model"


def test_every_texture_the_model_names_exists():
    names = ["field_mat.png"] + [
        f"aruco_{tag_id}.png" for tag_id in (*CORNER_TAG_IDS, ROBOT_TAG_ID, DEFENDER_TAG_ID)
    ]
    for name in names:
        assert (ASSETS / "textures" / name).exists()
