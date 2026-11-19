"""
CustomTkinter theming and utilities.
BlinkingLabel has been moved to statusbar.py
"""
import customtkinter as ctk
from typing import Callable, Any


def setup_theme(ui_config):
    """Setup CustomTkinter theme from config."""
    ctk.set_appearance_mode(ui_config.appearance_mode)
    ctk.set_default_color_theme(ui_config.color_theme)


class DebouncedCallback:
    """
    Debounces rapid callback invocations.
    Useful for slider changes and other high-frequency events.
    """
    
    def __init__(self, callback: Callable, delay_ms: int = 100, widget=None):
        """
        Args:
            callback: Function to call after debounce delay
            delay_ms: Delay in milliseconds
            widget: Tkinter widget for scheduling (required)
        """
        self.callback = callback
        self.delay_ms = delay_ms
        self.widget = widget
        self._pending_id = None
        self._last_args = None
        self._last_kwargs = None
    
    def __call__(self, *args, **kwargs):
        """Schedule callback, canceling any pending invocation."""
        self._last_args = args
        self._last_kwargs = kwargs
        
        if self._pending_id is not None and self.widget:
            self.widget.after_cancel(self._pending_id)
        
        if self.widget:
            self._pending_id = self.widget.after(self.delay_ms, self._execute)
        else:
            # No widget, execute immediately
            self._execute()
    
    def _execute(self):
        """Execute the callback with last received arguments."""
        self._pending_id = None
        if self.callback and self._last_args is not None:
            self.callback(*self._last_args, **self._last_kwargs)
    
    def cancel(self):
        """Cancel any pending callback."""
        if self._pending_id is not None and self.widget:
            self.widget.after_cancel(self._pending_id)
            self._pending_id = None


class ThrottledCallback:
    """
    Throttles callback invocations to at most once per interval.
    Unlike debounce, this executes immediately then ignores subsequent calls.
    """
    
    def __init__(self, callback: Callable, interval_ms: int = 100, widget=None):
        self.callback = callback
        self.interval_ms = interval_ms
        self.widget = widget
        self._can_call = True
    
    def __call__(self, *args, **kwargs):
        """Execute callback if not throttled."""
        if self._can_call:
            self._can_call = False
            if self.callback:
                self.callback(*args, **kwargs)
            
            if self.widget:
                self.widget.after(self.interval_ms, self._reset)
            else:
                self._reset()
    
    def _reset(self):
        """Reset throttle."""
        self._can_call = True