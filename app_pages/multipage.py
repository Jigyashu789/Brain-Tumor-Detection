import streamlit as st


class StreamlitAppManager:
    """
    Object-oriented page manager for organizing Streamlit multi-page layout.
    """
    def __init__(self, app_title: str, app_icon: str = "🧠") -> None:
        self.registered_pages = []
        self.app_title = app_title
        self.app_icon = app_icon

        st.set_page_config(
            page_title=self.app_title,
            page_icon=self.app_icon,
            layout="wide"
        )

    def register_page(self, page_title: str, render_callback) -> None:
        self.registered_pages.append({
            "title": page_title,
            "callback": render_callback
        })

    # Alias for legacy compatibility
    def add_page(self, title, func) -> None:
        self.register_page(title, func)

    def run(self) -> None:
        st.sidebar.markdown(f"## {self.app_icon} Navigation")
        selected_page = st.sidebar.radio(
            label="Select View",
            options=self.registered_pages,
            format_func=lambda page: page["title"]
        )
        
        st.title(f"{self.app_icon} {self.app_title}")
        st.markdown("---")
        selected_page["callback"]()


# Backward compatibility alias
MultiPage = StreamlitAppManager

