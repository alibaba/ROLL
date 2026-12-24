from copy import deepcopy

from roll.pipeline.agentic.env_manager.token_mask_utils import convert_list_content_str


def test_conversion_keeps_original_tool_call_arguments():
    message = {
        "role": "assistant",
        "content": [],
        "tool_calls": [{"function": {"name": "search", "arguments": '{"q": "memory"}'}}],
    }
    original = deepcopy(message)
    converted = convert_list_content_str([message], parse_tool_call_parameter_to_dict=True)[0]
    assert converted["tool_calls"][0]["function"]["arguments"] == {"q": "memory"}
    assert message == original


def test_malformed_call_falls_back_once_without_changing_history():
    message = {
        "role": "assistant",
        "content": [{"text": "plan"}],
        "tool_calls": [
            {"function": {"name": "search", "arguments": "{}"}},
            {"function": {"name": "visit", "arguments": "{"}},
        ],
    }
    original = deepcopy(message)
    expected = [{"role": "assistant", "content": "plan" + str(original["tool_calls"])}]
    for _ in range(2):
        assert convert_list_content_str([message], parse_tool_call_parameter_to_dict=True) == expected
        assert message == original
