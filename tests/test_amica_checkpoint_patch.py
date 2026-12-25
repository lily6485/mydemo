from scripts.patch_amica_checkpoint_support import patch_header, replace_once


def test_checkpoint_header_adds_iteration_state():
    source = (
        "integer :: numdecs = 0, maxdecs = 5, numrestarts = 0, maxrestarts = 3, restartiter = 10, histstep = 10\n"
        "integer :: numincs = 0, maxincs = 5\n"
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


def test_early_stop_checkpoint_counts_evaluated_likelihood_iteration():
    from scripts.patch_amica_checkpoint_support import patch_leave_iteration

    source = """   if (leave) then
      exit
   end if
"""
    result = patch_leave_iteration(source)
    assert "if (myrank == 0) last_completed_iter = iter" in result
    assert "exit" in result


def test_early_stop_patch_fails_closed_when_upstream_anchor_changes():
    from scripts.patch_amica_checkpoint_support import patch_leave_iteration

    try:
        patch_leave_iteration("if (leave) exit\\n")
    except ValueError as exc:
        assert "terminal evaluated iteration checkpoint" in str(exc)
    else:
        raise AssertionError("early-stop patch must fail closed on changed upstream source")
