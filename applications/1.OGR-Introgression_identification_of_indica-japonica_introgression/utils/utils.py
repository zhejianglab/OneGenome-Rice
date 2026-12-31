import os


def project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def resolve_project_path(path, root=None):
    """绝对路径保持不变；相对路径按仓库根目录解析。"""
    if path is None:
        return None
    text = os.path.expanduser(str(path).strip())
    if not text:
        return text
    if os.path.isabs(text):
        return os.path.abspath(text)
    base = root or project_root()
    return os.path.abspath(os.path.join(base, text))


def format_time(seconds):
    """将秒数转换为时分秒格式"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours > 0:
        return f"{hours}h {minutes}m {secs:.2f}s"
    elif minutes > 0:
        return f"{minutes}m {secs:.2f}s"
    else:
        return f"{secs:.2f}s"