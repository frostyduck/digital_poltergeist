import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass
from typing import List, Tuple
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


@dataclass
class PoltergeistAction:
    id: int
    name: str
    short_name: str
    freq_pct: float       # Частота по статистике 906 случаев (%)
    energy_cost: float    # Затраты энергии агента
    fear_impact: float    # Базовый вклад в страх
    absurd_impact: float  # Вклад в когнитивный диссонанс / неопределенность
    blame_shift: float    # Потенциал смещения вины на фокальное лицо
    visibility: float     # Заметность для камер/исследователей


ACTION_CATALOG: List[PoltergeistAction] = [
    PoltergeistAction(0,  "Пауза (затишье)", "Пауза", 100.0, 0.0, 0.0, 0.0, 0.0, 0.00),
    PoltergeistAction(1,  "Перемещение мелких предметов", "Мелкие предм.", 60.0, 12.0, 0.18, 0.40, 0.45, 0.30),
    PoltergeistAction(2,  "Шумы (шаги, голоса, скрежет)", "Шумы/шаги", 46.0, 8.0,  0.25, 0.28, 0.15, 0.12),
    PoltergeistAction(3,  "Стуки (в стены, кровать, потолок)", "Стуки", 43.0, 7.0,  0.22, 0.22, 0.10, 0.10),
    PoltergeistAction(4,  "Высокая энергия (тяжелая мебель, двери)", "Тяж. мебель", 39.0, 32.0, 0.65, 0.35, 0.05, 0.75),
    PoltergeistAction(5,  "Агрессия (сдергивание с постели, толчки)", "Агрессия", 29.0, 36.0, 0.80, 0.25, 0.10, 0.70),
    PoltergeistAction(6,  "Призраки, фигуры, ощущение присутствия", "Фигуры/присут.", 28.0, 18.0, 0.55, 0.45, 0.05, 0.10),
    PoltergeistAction(7,  "Аппорты (исчезновение/появление вещей)", "Аппорты", 24.0, 20.0, 0.20, 0.75, 0.65, 0.25),
    PoltergeistAction(8,  "Необычные траектории, точные броски", "Траектории", 23.0, 22.0, 0.35, 0.65, 0.50, 0.55),
    PoltergeistAction(9,  "Общение (надписи, СМС, раскладка вещей)", "Надписи/общ.", 18.0, 19.0, 0.30, 0.80, 0.70, 0.40),
    PoltergeistAction(10, "Воздействие на замки и задвижки дверей", "Замки/двери", 14.0, 14.0, 0.25, 0.45, 0.40, 0.30),
    PoltergeistAction(11, "Поджоги, самовозгорания", "Поджоги", 12.0, 48.0, 0.90, 0.40, 0.55, 0.85),
    PoltergeistAction(12, "Самопроизвольные поломки, свечи, растения", "Поломки", 11.0, 16.0, 0.20, 0.50, 0.60, 0.35),
    PoltergeistAction(13, "Синхронизация/общение с умершими", "Тема умерших", 10.0, 18.0, 0.60, 0.60, 0.10, 0.05),
    PoltergeistAction(14, "Световые эффекты, вспышки", "Свет. эффекты", 8.0,  13.0, 0.30, 0.40, 0.05, 0.25),
    PoltergeistAction(15, "Электрические помехи, сбои техники", "Электросбои", 6.0,  15.0, 0.15, 0.50, 0.20, 0.20),
    PoltergeistAction(16, "Мелодии, дверные звонки", "Звонки/мелод.", 5.0,  11.0, 0.15, 0.45, 0.25, 0.15),
    PoltergeistAction(17, "Феномены с водой (лужи на полу/потолке)", "Вода/лужи", 5.0,  26.0, 0.25, 0.70, 0.50, 0.50),
    PoltergeistAction(18, "Поток холодного воздуха", "Холод. воздух", 4.0,  10.0, 0.30, 0.30, 0.00, 0.05),
    PoltergeistAction(19, "Мгновенный нагрев предметов", "Нагрев предм.", 3.0,  19.0, 0.35, 0.60, 0.15, 0.15),
    PoltergeistAction(20, "Имитация одержимости фокального лица", "Одержимость", 3.0,  42.0, 0.75, 0.55, 0.90, 0.60),
    PoltergeistAction(21, "Мгновенные запахи", "Запахи", 3.0,  10.0, 0.20, 0.45, 0.15, 0.02),
]

ROOMS = ["Детская (ФЛ)", "Спальня ролей", "Кухня-гостиная", "Коридор/Санузел"]


class PoltergeistDigitalTwinEnv(gym.Env):
    """
    Пространственно-психологическая среда полтергейста с редкими вспышками (burst-динамика).
    Шаг симуляции = 1 час.
    """
    def __init__(self, max_steps: int = 168):
        super().__init__()
        self.max_steps = max_steps
        self.num_actions = len(ACTION_CATALOG)
        self.num_rooms = len(ROOMS)

        self.action_space = spaces.MultiDiscrete([self.num_actions, self.num_rooms])
        # 24 признака: добавлен surprise_factor (эффект внезапности после паузы)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(24,), dtype=np.float32)

        self.family_profiles = {
            "child_focal": np.array([1.3, 0.9, 0.0]),
            "mother":      np.array([1.2, 1.3, 0.7]),
            "father":      np.array([0.6, 1.4, 1.4]),
            "grandma":     np.array([1.4, 0.8, 0.3]),
        }
        self.member_keys = list(self.family_profiles.keys())
        self.reset()

    def _update_family_positions(self, hour: int) -> np.ndarray:
        """Суточный маршрут семьи (-1 означает отсутствие дома: школа/работа)."""
        if 0 <= hour < 7 or hour == 23:  # Ночь (все спят по спальням)
            return np.array([0, 1, 1, 0])
        elif 7 <= hour < 9:              # Утренние сборы
            return np.array([3, 2, 2, 2])
        elif 9 <= hour < 15:             # День: ФЛ в школе (-1), родители на работе (-1), бабушка дома
            return np.array([-1, -1, -1, 2])
        elif 15 <= hour < 18:            # После школы: ФЛ и бабушка дома
            return np.array([0, -1, -1, 2])
        elif 18 <= hour < 21:            # Вечер: вся семья дома
            return np.array([0, 2, 2, 2])
        else:                            # Сумерки перед сном (21-22)
            return np.array([0, 1, 2, 3])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.hour = 15
        self.agent_energy = 0.55
        self.surprise_factor = 0.80      # Накапливается в паузах, падает при частых действиях
        self.hours_since_last_event = 6

        self.psych_state = np.zeros((4, 3), dtype=np.float32)
        self.psych_state[0, 1] = 0.25
        self.room_valence = np.zeros(self.num_rooms, dtype=np.float32)
        self.action_habituation = np.zeros(self.num_actions, dtype=np.float32)
        self.camera_scrutiny = 0.05
        self.positions = self._update_family_positions(self.hour)

        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        obs = [
            self.hour / 23.0,
            self.agent_energy,
            self.surprise_factor,
            self.camera_scrutiny,
            *self.room_valence,
        ]
        for i in range(4):
            pos_norm = (self.positions[i] + 1) / 4.0  # -1..3 -> 0..1
            obs.extend([
                pos_norm,
                self.psych_state[i, 0],
                self.psych_state[i, 1],
                self.psych_state[i, 2],
            ])
        return np.clip(np.array(obs, dtype=np.float32), 0.0, 1.0)

    def step(self, action: Tuple[int, int]):
        act_id, target_room = int(action[0]), int(action[1])
        act = ACTION_CATALOG[act_id]
        self.step_count += 1
        self.hour = (self.hour + 1) % 24
        self.positions = self._update_family_positions(self.hour)

        # Медленная инерция психики (эффект от редкого шока держится много часов)
        self.psych_state *= 0.965
        self.room_valence *= 0.95
        self.action_habituation *= 0.94

        # Если фокального лица нет дома (-1), привязка энергии слабая
        # Снижаем фоновую регенерацию в 2.5 раза (энергия в дефиците -> выгодны дешевые действия 1, 2, 3)
        focal_at_home = (self.positions[0] != -1)
        base_regen = 0.010 if focal_at_home else 0.002
        focal_tension = float(np.mean(self.psych_state[0, :2]))
        self.agent_energy = min(1.0, self.agent_energy + base_regen + 0.015 * focal_tension)

        reward = 0.0
        terminated = False

        cost_norm = act.energy_cost / 100.0
        if not focal_at_home:
            cost_norm *= 2.5

        # ПОРОГ СТАДИЙНОСТИ (поле Левина): редкие действия (<35% по Готье) требуют разогретой комнаты
        required_valence = max(0.0, (45.0 - act.freq_pct) / 70.0)
        if act_id > 0 and (self.agent_energy < cost_norm or self.room_valence[target_room] < required_valence):
            # Если поле не разогрето или нет сил — действие срывается в базовые стуки/шорохи/мелкие предметы (1..3)
            if self.agent_energy >= 0.08:
                act_id = int(np.random.choice([1, 2, 3], p=[0.40, 0.31, 0.29]))
                act = ACTION_CATALOG[act_id]
                cost_norm = act.energy_cost / 100.0
            else:
                act_id = 0
                act = ACTION_CATALOG[0]
            reward -= 0.25

        if act_id > 0 and self.agent_energy < cost_norm:
            act_id = 0
            act = ACTION_CATALOG[0]
            reward -= 0.4

        if act_id == 0:
            # ПАУЗА: растет эффект внезапности, агент не тратит силы впустую
            self.hours_since_last_event += 1
            self.surprise_factor = min(1.0, self.surprise_factor + 0.12)
            # Небольшой бонус за выдержку паузы, пока семья уже «накручена»
            if np.mean(self.psych_state[:, 1]) > 0.35:
                reward += 0.35
        else:
            # АКТИВНЫЙ ЭПИЗОД
            self.agent_energy -= cost_norm

            # Штраф за слишком частый спам событиями каждый час
            if self.hours_since_last_event == 0:
                reward -= 0.65

            # Бонус за физическую экономичность (естественный приор частоты Готье)
            gautier_prior_bonus = 0.6 * (act.freq_pct / 60.0)
            reward += gautier_prior_bonus

            novelty = 1.0 / (1.0 + 1.8 * self.action_habituation[act_id])
            self.action_habituation[act_id] += 1.0

            # Влияние эффекта внезапности (после долгой тишины удар в 1.8 раза сильнее)
            surprise_mult = 0.5 + 1.3 * self.surprise_factor
            time_mult = 1.35 if (self.hour >= 20 or self.hour <= 2) else 0.9
            focal_in_room = (self.positions[0] == target_room)
            focal_mult = 1.35 if focal_in_room else (0.8 if focal_at_home else 0.25)

            self.room_valence[target_room] = min(
                1.0, self.room_valence[target_room] + 0.30 * (act.fear_impact + act.absurd_impact) * surprise_mult
            )

            witnesses = [i for i in range(4) if self.positions[i] == target_room]

            for i in range(4):
                if self.positions[i] == -1:
                    continue  # Члена семьи нет дома
                prof = self.family_profiles[self.member_keys[i]]
                presence_factor = 1.0 if i in witnesses else 0.35

                impact_scale = novelty * surprise_mult * time_mult * focal_mult * presence_factor
                d_fear = act.fear_impact * prof[0] * impact_scale
                d_absurd = act.absurd_impact * prof[1] * impact_scale

                only_focal_witness = (witnesses == [0])
                blame_context = 1.7 if only_focal_witness else 0.55
                d_blame = act.blame_shift * prof[2] * blame_context * novelty * surprise_mult

                self.psych_state[i, 0] = min(1.0, self.psych_state[i, 0] + 0.45 * d_fear)
                self.psych_state[i, 1] = min(1.0, self.psych_state[i, 1] + 0.50 * d_absurd)
                self.psych_state[i, 2] = min(1.0, self.psych_state[i, 2] + 0.45 * d_blame)

            # Расходуем фактор внезапности после удара
            self.surprise_factor *= 0.35
            self.hours_since_last_event = 0

            # Приор Б. Готье: легкий штраф за экзотические действия без предварительного разогрева поля
            if act.freq_pct < 15.0 and self.room_valence[target_room] < 0.4:
                reward -= 0.5

            # Штраф Люкаду за попадание под камеры
            detection_risk = act.visibility * self.camera_scrutiny * (1.3 if len(witnesses) > 1 else 0.7)
            if detection_risk > 0.18:
                reward -= 4.5 * detection_risk

            # Подпитка энергии от эмоционального всплеска
            self.agent_energy = min(1.0, self.agent_energy + 0.10 * float(np.mean(self.psych_state[:, 1])))

        mean_fear = float(np.mean(self.psych_state[:, 0]))
        mean_absurd = float(np.mean(self.psych_state[:, 1]))
        mean_blame = float(np.mean(self.psych_state[1:, 2]))

        if mean_fear + mean_absurd > 0.85:
            self.camera_scrutiny = min(1.0, self.camera_scrutiny + 0.05)
        else:
            self.camera_scrutiny = max(0.05, self.camera_scrutiny * 0.96)

        # Гомеостатическая награда за состояние среды
        fear_homeostasis = max(0.0, 1.0 - 2.2 * abs(mean_fear - 0.42))
        reward += 1.4 * mean_absurd + 1.2 * mean_blame + 0.7 * fear_homeostasis

        if mean_fear > 0.88:
            reward -= 15.0
            terminated = True

        truncated = self.step_count >= self.max_steps
        info = {
            "act_id": act_id,
            "event": act.short_name,
            "room_id": target_room,
            "room": ROOMS[target_room],
            "mean_fear": mean_fear,
            "mean_absurd": mean_absurd,
            "mean_blame": mean_blame,
        }
        return self._get_obs(), float(reward), terminated, truncated, info


def plot_academic_results(history: dict, prefix: str = "fig_poltergeist"):
    """Последовательное построение и сохранение 4 отдельных академических графиков."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.3,
    })

    t = np.arange(len(history["fear"]))

    # --- ГРАФИК 1: Психологический гомеостаз семьи ---
    fig1, ax1 = plt.subplots(figsize=(9, 5), dpi=200)
    ax1.plot(t, history["absurd"], label="Когнитивный диссонанс (абсурд)", color="#1f77b4", lw=2.0)
    ax1.plot(t, history["blame"], label="Смещение вины на фокальное лицо", color="#ff7f0e", lw=2.0)
    ax1.plot(t, history["fear"], label="Средний уровень страха семьи", color="#d62728", lw=1.8, ls="--")
    ax1.plot(t, history["cameras"], label="Инструментальный контроль (камеры)", color="#2ca02c", lw=1.5, ls=":")
    ax1.axhspan(0.35, 0.55, color="#d62728", alpha=0.08, label="Целевая зона гомеостаза страха")
    ax1.set_title("Динамика психологического состояния семьи и контроля среды")
    ax1.set_xlabel("Время симуляции, ч (7 суток)")
    ax1.set_ylabel("Нормированный уровень [0..1]")
    ax1.set_ylim(-0.02, 1.05)
    ax1.legend(loc="upper left", fontsize=9.5, framealpha=0.9)
    fig1.tight_layout()
    fig1.savefig(f"{prefix}_1_psychology.png", bbox_inches="tight")
    plt.show()

    # --- ГРАФИК 2: Энергетический буфер агента и дискретные вспышки ---
    fig2, ax2 = plt.subplots(figsize=(9, 5), dpi=200)
    ax2.plot(t, history["energy"], label="Запас энергии агента", color="#9467bd", lw=2.0)
    ax2.plot(t, history["surprise"], label="Потенциал внезапности (накопление в паузах)", color="#17becf", lw=1.5, ls="--")
    event_times = [i for i, a in enumerate(history["act_id"]) if a > 0]
    event_energies = [history["energy"][i] for i in event_times]
    ax2.scatter(event_times, event_energies, color="#d62728", s=45, zorder=5,
                label=f"Активные эпизоды ПГ (всего {len(event_times)} за 168 ч)")
    ax2.set_title("Энергетический баланс агента и импульсный характер эпизодов")
    ax2.set_xlabel("Время симуляции, ч (7 суток)")
    ax2.set_ylabel("Уровень ресурса [0..1]")
    ax2.set_ylim(-0.02, 1.08)
    ax2.legend(loc="upper right", fontsize=9.5, framealpha=0.9)
    fig2.tight_layout()
    fig2.savefig(f"{prefix}_2_energy_bursts.png", bbox_inches="tight")
    plt.show()

    # --- ГРАФИК 3: Сравнение репертуара агента со статистикой (906 случаев) ---
    fig3, ax3 = plt.subplots(figsize=(10, 5.5), dpi=200)
    active_acts = [a for a in history["act_id"] if a > 0]
    top_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    labels = [ACTION_CATALOG[i].short_name for i in top_ids]
    gautier_freqs = np.array([ACTION_CATALOG[i].freq_pct for i in top_ids], dtype=float)
    gautier_norm = 100.0 * gautier_freqs / np.sum(gautier_freqs)

    if len(active_acts) > 0:
        counts = np.array([active_acts.count(i) for i in top_ids], dtype=float)
        sim_norm = 100.0 * counts / max(1.0, np.sum(counts))
    else:
        sim_norm = np.zeros_like(gautier_norm)

    x = np.arange(len(top_ids))
    w = 0.38
    ax3.bar(x - w/2, gautier_norm, width=w, label="Эмпирическая база (n=906 случаев)", color="#7f7f7f", alpha=0.85)
    ax3.bar(x + w/2, sim_norm, width=w, label="Обученный RL-агент (цифровой двойник)", color="#1f77b4", alpha=0.9)
    ax3.set_title("Структура выбранных действий агента и эмпирическая статистика")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, rotation=30, ha="right", fontsize=9.5)
    ax3.set_ylabel("Относительная доля в репертуаре, %")
    ax3.legend(loc="upper right", fontsize=9.5)
    fig3.tight_layout()
    fig3.savefig(f"{prefix}_3_action_distribution.png", bbox_inches="tight")
    plt.show()

    # --- ГРАФИК 4: Тепловая карта поля напряжения Курта Левина ---
    fig4, ax4 = plt.subplots(figsize=(9, 4.5), dpi=200)
    valence_matrix = np.array(history["room_valence"]).T
    im = ax4.imshow(valence_matrix, aspect="auto", cmap="YlOrRd", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax4.set_title("Пространственно-временная карта поля напряжения К. Левина")
    ax4.set_xlabel("Время симуляции, ч (7 суток)")
    ax4.set_yticks(np.arange(len(ROOMS)))
    ax4.set_yticklabels(ROOMS, fontsize=10)
    ax4.grid(False)
    cbar = fig4.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    cbar.set_label("Валентность тревоги в зоне [0..1]", fontsize=9.5)
    fig4.tight_layout()
    fig4.savefig(f"{prefix}_4_lewin_heatmap.png", bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    env = PoltergeistDigitalTwinEnv(max_steps=168)  # 7 суток (168 часов)

    try:
        from stable_baselines3 import PPO
        model = PPO("MlpPolicy", env, verbose=0, learning_rate=3e-4, n_steps=512, batch_size=64, ent_coef=0.04)
        print("Обучение агента (PPO, 25 000 шагов)...")
        model.learn(total_timesteps=25_000)
        use_rl = True
    except ImportError:
        print("stable-baselines3 не установлен — запуск калиброванной импульсной политики...")
        use_rl = False

    obs, _ = env.reset(seed=42)
    history = {
        "fear": [], "absurd": [], "blame": [], "cameras": [],
        "energy": [], "surprise": [], "act_id": [], "room_valence": []
    }

    weights = np.array([a.freq_pct for a in ACTION_CATALOG[1:]], dtype=float)
    weights /= weights.sum()

    for step in range(168):
        if use_rl:
            action, _ = model.predict(obs, deterministic=False)
        else:
            # Импульсная политика: действует только когда ФЛ дома, накоплена внезапность и энергия
            focal_room = int(env.positions[0])
            if focal_room != -1 and env.surprise_factor > 0.65 and env.agent_energy > 0.35 and np.random.rand() < 0.45:
                act_id = int(np.random.choice(np.arange(1, len(ACTION_CATALOG)), p=weights))
                action = (act_id, focal_room)
            else:
                action = (0, 0)  # Пауза

        obs, reward, term, trunc, info = env.step(action)
        history["fear"].append(info["mean_fear"])
        history["absurd"].append(info["mean_absurd"])
        history["blame"].append(info["mean_blame"])
        history["cameras"].append(env.camera_scrutiny)
        history["energy"].append(env.agent_energy)
        history["surprise"].append(env.surprise_factor)
        history["act_id"].append(info["act_id"])
        history["room_valence"].append(env.room_valence.copy())

        if term or trunc:
            break

    active_count = sum(1 for a in history["act_id"] if a > 0)
    print(f"Симуляция недели завершена: активных часов с эпизодами — {active_count} из {len(history['act_id'])} ч.")
    plot_academic_results(history)