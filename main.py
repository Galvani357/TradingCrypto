#!/usr/bin/env python3
"""
Point d'entrée principal du bot de trading crypto.
Gère l'initialisation, l'orchestration des modules et l'arrêt propre.
"""

import asyncio
import signal
import sys
import threading
from pathlib import Path
from typing import Optional

# Ajoute la racine du projet au path
sys.path.insert(0, str(Path(__file__).parent))

from core.bot_engine import BotEngine
from utils.logger import get_logger, initialize_logging
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer

# Variables globales
bot_instance: Optional[BotEngine] = None
logger = None
bot_loop: Optional[asyncio.AbstractEventLoop] = None


def signal_handler(signum, frame):
    """Gère les signaux d'arrêt pour une fermeture propre"""
    global bot_instance, bot_loop, logger
    if logger:
        logger.warning(f"Signal {signum} reçu, arrêt en cours...")
    if bot_instance and bot_loop:
        try:
            asyncio.run_coroutine_threadsafe(bot_instance.shutdown(), bot_loop)
        except Exception:
            if logger:
                logger.exception("Impossible de planifier shutdown sur la loop du bot")
            else:
                print("Impossible de planifier shutdown sur la loop du bot")
    else:
        sys.exit(0)


def lancer_dashboard_qt(bot_instance: BotEngine):
    """Affiche le dashboard — appelé depuis le thread GUI"""
    dashboard = bot_instance._modules.get("dashboard")
    if dashboard and hasattr(dashboard.instance, "show"):
        dashboard.instance.show()


async def lancer_bot():
    """Lance le moteur du bot et gère son cycle de vie (exécuté dans un thread séparé)"""
    global bot_instance, logger, bot_loop

    initialize_logging()
    logger = get_logger("TradingBot")
    logger.info("🚀 Démarrage du bot de trading crypto...")

    bot_instance = BotEngine()
    logger.info("🤖 Initialisation du moteur du bot...")

    bot_loop = asyncio.get_running_loop()

    logger.info("✅ Lancement du moteur...")
    await bot_instance.start()

    try:
        while bot_instance.is_running():
            await asyncio.sleep(1)
    finally:
        await bot_instance.shutdown()
        logger.info("👋 Arrêt du bot terminé")


def _run_bot_in_thread():
    """Wrapper pour exécuter la coroutine lancer_bot() dans un thread séparé"""
    try:
        asyncio.run(lancer_bot())
    except Exception as e:
        try:
            get_logger(__name__).exception(f"Erreur bot thread: {e}")
        except Exception:
            print(f"Erreur bot thread: {e}")


if __name__ == "__main__":
    try:
        app = QApplication(sys.argv)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        if sys.platform == "win32":
            signal.signal(signal.SIGBREAK, signal_handler)

        bot_thread = threading.Thread(target=_run_bot_in_thread, daemon=True)
        bot_thread.start()

        dashboard_timer = QTimer()
        dashboard_timer.setInterval(300)

        def _try_show():
            global bot_instance
            try:
                if bot_instance:
                    dashboard = bot_instance._modules.get("dashboard")
                    if dashboard and hasattr(dashboard.instance, "show"):
                        dashboard.instance.show()
                        dashboard_timer.stop()
            except Exception:
                dashboard_timer.stop()

        dashboard_timer.timeout.connect(_try_show)
        dashboard_timer.start()

        sys.exit(app.exec())
    except KeyboardInterrupt:
        print("\nArrêt demandé... nettoyage en cours")
    except Exception as e:
        print(f"Erreur fatale : {e}")
        sys.exit(1)