import logging

from rich.console import Console

from instanovo.utils.colorlogging import ColorLog


def test_matplotlib_info_is_hidden() -> None:
    """Matplotlib's INFO lines, such as "generated new fontManager", don't reach the log, its warnings do."""
    ColorLog(Console(), "colorlogging_test")
    font_manager = logging.getLogger("matplotlib.font_manager")
    assert not font_manager.isEnabledFor(logging.INFO)
    assert font_manager.isEnabledFor(logging.WARNING)
