"""Your rules in filters.py: these pin the behaviour the archive relied on. Add your own cases."""
from trawsgrifio.filters import is_junk, pick_language


def test_junk():
    assert is_junk(" Thank you. ")
    assert is_junk("")
    assert not is_junk("Bore da i chi gyd")


def test_language():
    assert pick_language("es", 0.9) == "es"
    assert pick_language("es", 0.3) == "cy"   # not sure it is Spanish
    assert pick_language("en", 0.8) == "cy"   # Welsh singing taken for English
    assert pick_language("cy", 0.6) == "cy"


def test_tags_and_music_are_junk():
    for t in ["[Music]", "(aplausos)", "*risas*", "♪ ♪", "...", "[Cerddoriaeth] ♪"]:
        assert is_junk(t), t
    for t in ["Diolch", "[Music] Bore da", "Iawn."]:
        assert not is_junk(t), t


def test_hallucination_signs():
    from trawsgrifio.filters import looks_hallucinated
    assert looks_hallucinated(5.1, -0.3, 0.0)        # "mefodd mefodd mefodd ..."
    assert looks_hallucinated(1.4, -1.3, 0.8)        # not speech, and unsure
    assert not looks_hallucinated(1.5, -0.4, 0.05)   # ordinary speech
    assert not looks_hallucinated(1.5, -1.3, 0.1)    # unsure but speech: keep it
