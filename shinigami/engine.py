"""The Shinigami engine class: composition of evaluation, search and personality."""

import logging
from typing import Optional

from .book import MassiveDiskBook
from .config import ShinigamiConfig
from .evaluation import EvaluationMixin
from .nnue import FastNNUE
from .personality import PersonalityMixin
from .search import SearchMixin
from .tablebases import Tablebases
from .training import AdvancedTrainingModule
from .transposition import TranspositionTable
from .user_model import UserModel


class ShinigamiEngine(EvaluationMixin, SearchMixin, PersonalityMixin):
    def __init__(self, tt: Optional[TranspositionTable] = None, config: Optional[ShinigamiConfig] = None,
                 book_path: str = "book.bin"):
        self.config = config or ShinigamiConfig()
        self.tb = Tablebases(self.config.SYZYGY_PATH, self.config.GAVIOTA_PATH)
        self.massive_book = MassiveDiskBook(book_path)
        self.tt = tt or TranspositionTable(self.config.HASH_MB)
        self.eval_cache_max_size = 200_000
        self.contempt = 0
        self.user_model: Optional[UserModel] = None
        self.difficulty = 'medium'
        self.talk = True                      # print/speak trash talk

        self.nnue = None
        if self.config.USE_NNUE:
            self.enable_nnue(True)

        self.training_module = AdvancedTrainingModule()
        self._init_search()
        self.refresh_eval_tables()

    # Tablebase compatibility accessors -------------------------------------
    @property
    def tablebase(self):
        return self.tb.syzygy

    @property
    def gaviota_tablebase(self):
        return self.tb.gaviota

    def enable_nnue(self, enabled: bool):
        self.config.USE_NNUE = enabled
        if not enabled:
            self.nnue = None
            return
        try:
            self.nnue = FastNNUE(self.config.NNUE_FILE, use_quantized=self.config.USE_QUANTIZED_NNUE)
            if not self.nnue.initialized:
                self.nnue = None
        except Exception as e:
            logging.warning(f"NNUE initialization failed: {e}")
            self.nnue = None

    def resize_hash(self, size_mb: int):
        self.config.HASH_MB = max(1, size_mb)
        self.tt = TranspositionTable(self.config.HASH_MB)

    def close(self):
        self.tb.close()
        self.training_module.close()
