import pytest

from treewatch.cli import build_parser, main

PIPELINE_COMMANDS = [
    "clean-register",
    "inventory-media",
    "group-visits",
    "review-visits",
    "match-candidates",
    "tree-matches-template",
]


def test_missing_command_is_an_error():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


@pytest.mark.parametrize("command", PIPELINE_COMMANDS)
def test_every_pipeline_command_is_available(command):
    assert build_parser().parse_args([command]).command == command


def test_template_command_refuses_to_write_the_owner_file():
    with pytest.raises(SystemExit, match="owner"):
        main(["tree-matches-template", "--output", "manifests/tree_matches.csv"])
