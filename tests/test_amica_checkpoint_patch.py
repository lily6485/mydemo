from scripts.patch_amica_checkpoint_support import patch_header, replace_once


def test_checkpoint_header_adds_iteration_state():
    source = (
        "integer :: numdecs = 0, maxdecs = 5, numrestarts = 0, maxrestarts = 3, restartiter = 10, histstep = 10\\n"
        "integer :: numincs = 0, maxincs = 5\\n"
    )
    result = patch_header(source)
    assert "resume_iter = 0" in result
    assert "segment_end_iter = 0" in result
    assert "last_completed_iter = 0" in result


def test_replace_once_fails_closed_on_missing_or_ambiguous_source():
    for source, anchor, count in (("nothing", "x", 0), ("x x", "x", 2)):
        try:
            replace_once(source, anchor, "y", "test")
        except ValueError as exc:
            assert f"found {count}" in str(exc)
        else:
            raise AssertionError("source patch must fail closed")
