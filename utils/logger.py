import logging
from dataclasses import dataclass

@dataclass
class LoggerConfig:
    name: str = "my_project"
    level: int = logging.INFO


def get_logger(name: str | None = None, level: int | None = None) -> logging.Logger:
    cfg = LoggerConfig(name=name or LoggerConfig.name, level=level or LoggerConfig.level)
    logger = logging.getLogger(cfg.name)
    if not logger.handlers:
        logger.setLevel(cfg.level)
        ch = logging.StreamHandler()
        ch.setLevel(cfg.level)
        formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%Y-%m-%d %H:%M:%S")
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger
