"""Tests of the launcher's planning logic (no MATLAB needed)."""
import run_patterns_25x25 as r


def make(tmp_path, names):
    for n in names:
        p = tmp_path / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    return tmp_path


def test_files_follow_the_graph_numbering(tmp_path):
    # sample_<i>.pt numbers follow sorted(glob(...)): 10 comes before 2
    root = make(tmp_path, ["Batch-1/Mat_Files/Antenna_Seed_3.mat", "Batch-0/Mat_Files/Antenna_Seed_2.mat",
                           "Batch-0/Mat_Files/Antenna_Seed_10.mat", "Batch-0/log.txt", "Batch-0/Mat_Files/notes.txt"])
    assert r.list_files(root) == ["Batch-0/Mat_Files/Antenna_Seed_10.mat", "Batch-0/Mat_Files/Antenna_Seed_2.mat",
                                  "Batch-1/Mat_Files/Antenna_Seed_3.mat"]


def test_blocks_cover_every_antenna_once():
    blocks = r.make_blocks(list(enumerate(f"f{i}" for i in range(123))), 50)
    assert [len(b) for b in blocks] == [50, 50, 23]
    assert [i for b in blocks for i, _ in b] == list(range(123))
    assert blocks[2][0] == (100, "f100")


def test_pending_skips_finished_blocks_and_ignores_partial_files(tmp_path):
    make(tmp_path, ["patterns_00001.mat", "patterns_00002.99.tmp.mat"])
    assert r.pending_blocks(tmp_path, 4) == [0, 2, 3]


def test_job_file_lines(tmp_path):
    blocks = r.make_blocks(list(enumerate(["a.mat", "b.mat", "c.mat"])), 2)
    p = tmp_path / "job.txt"
    r.write_job(p, blocks, [1, 0])
    assert p.read_text() == "1\t2\tc.mat\n0\t0\ta.mat\n0\t1\tb.mat\n"


def test_plan_change_is_refused(tmp_path):
    files = ["a.mat", "b.mat"]
    r.check_plan(tmp_path, files, 2)
    r.check_plan(tmp_path, files, 2)
    for bad in ((["a.mat"], 2), (files, 3)):
        try:
            r.check_plan(tmp_path, *bad)
        except SystemExit as e:
            assert "different" in str(e)
        else:
            raise AssertionError("a changed plan must stop the run")


def test_family_follows_grandchildren_only_of_our_processes():
    # launcher 10 -> MATLAB 11 -> window 12 -> renderer 13; 20/21 belong to a MATLAB the user opened
    rows = [(13, 12), (12, 11), (11, 10), (21, 20), (20, 5)]
    assert r.family({10}, rows) == {10, 11, 12, 13}
    # parents that have already exited are remembered between polls
    assert r.family({10, 11, 12}, [(13, 12), (21, 20)]) == {10, 11, 12, 13}


def test_small_runs_still_use_every_process():
    assert r.job_size(20, 6) == 3          # the pilot: 7 jobs for 6 processes (4 blocks each would give only 5)
    assert r.job_size(1977, 6) == r.BLOCKS_PER_JOB
    assert r.job_size(2, 6) == 1


def test_selection_keeps_graph_numbers_and_order(tmp_path):
    p = tmp_path / "selection.csv"
    p.write_text("sample_idx,file,cls\n2,c.mat,single_band\n0,a.mat,non_functioning\n")
    assert r.read_selection(p, ["a.mat", "b.mat", "c.mat"]) == [(2, "c.mat"), (0, "a.mat")]


def test_selection_from_another_file_list_is_refused(tmp_path):
    p = tmp_path / "selection.csv"
    p.write_text("sample_idx,file,cls\n1,c.mat,single_band\n")
    try:
        r.read_selection(p, ["a.mat", "b.mat", "c.mat"])
    except SystemExit as e:
        assert "does not match" in str(e)
    else:
        raise AssertionError("a mismatched selection must stop the run")
