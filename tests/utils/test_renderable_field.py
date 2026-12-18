from roll.utils.str_utils import contains_renderable_field


def test_literal_braces_do_not_require_observation_metadata():
    template = "{{actions_left}}: {observation}"
    assert not contains_renderable_field(template, "actions_left")
    assert contains_renderable_field(template, "observation")
    assert not contains_renderable_field("{actions_leftover}", "actions_left")


def test_escaped_braces_around_real_fields_and_nested_width():
    for template in ("{{{turn_idx}}}", "{turn_idx:02d}", "{turn_idx!r}",
                     "{turn_idx.real}", "{turn_idx[0]}", "{value:{turn_idx}}"):
        assert contains_renderable_field(template, "turn_idx")

def test_unclosed_field_is_not_renderable():
    assert not contains_renderable_field("{turn_idx", "turn_idx")
