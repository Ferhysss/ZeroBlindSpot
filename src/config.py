import yaml
import os
import logging

class Config:
    def __init__(self):
        self.config_path = "config/config.yaml"
        self.config = self._load_config()

    def _load_config(self):
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, "r", encoding='utf-8') as f:
                    return yaml.safe_load(f) or {}
            return {}
        except Exception as e:
            logging.error(f"Config load failed: {str(e)}")
            return {}

    def get(self, key, default=None):
        return self.config.get(key, default)

    def update(self, key, value):
        self.config[key] = value
        self.save()

    def save(self):
        try:
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            with open(self.config_path, "w", encoding='utf-8') as f:
                yaml.safe_dump(self.config, f)
        except Exception as e:
            logging.error(f"Config save failed: {str(e)}")