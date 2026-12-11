"""Reglas de caída con zona de duda.

El modelo de pose da 17 puntos por fotograma. Este módulo decide, fotograma a
fotograma, en qué estado está la persona:

    NORMAL ──(bajada brusca / en el suelo / desaparece tras bajar)──► DUDA
    DUDA   ──(se levanta y sigue levantada T_RECUPERADO s)──────────► NORMAL
    DUDA   ──(sigue en el suelo o sin verse T_SUELO_AVISO s)────────► CAIDA ──► AVISO
    CAIDA  ──(se levanta y sigue levantada T_RECUPERADO s)──────────► NORMAL

Cada constante está justificada en docs/definicion_caida.md (sección 5).
No guarda imágenes ni reconoce caras: solo trabaja con los 17 puntos.
Uso:
    detector = DetectorCaidas()
    decision = detector.actualizar(t, puntos, caja, ancho, alto)
"""
import math
from collections import deque
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Orden de los 17 puntos (COCO). Norma 3: el 11 es la cadera izquierda.
# ---------------------------------------------------------------------------
NARIZ = 0
HOMBRO_IZQ, HOMBRO_DER = 5, 6
CADERA_IZQ, CADERA_DER = 11, 12
TOBILLO_IZQ, TOBILLO_DER = 15, 16

# ---------------------------------------------------------------------------
# Constantes de decisión (ver docs/definicion_caida.md, tabla D1-D9)
# ---------------------------------------------------------------------------
# D1 · Segundos en el suelo antes de avisar al familiar
T_SUELO_AVISO = 30.0
# D2 · Velocidad de bajada de los hombros, en alturas de la persona por segundo
V_CAIDA_MIN = 0.8
VENTANA_VEL = 0.5          # s sobre los que se mide esa velocidad
# D3 · Cuándo se considera que el cuerpo está "en el suelo"
ANG_TUMBADO = 60.0         # grados del tronco respecto a la vertical
RATIO_TUMBADO = 1.2        # ancho/alto de la caja de la persona
ALTURA_BAJA = 0.55         # altura actual / altura de pie
T_CONFIRMA_SUELO = 1.0     # s seguidos en el suelo para entrar en DUDA sin bajada brusca (caída lenta).
                           # Es corto a propósito: la DUDA no avisa, solo empieza a contar.
# D4 · Cama y sofá: zonas donde estar tumbado es normal (coordenadas 0-1 del fotograma).
#      Las marca el instalador una vez por cámara. Lista de polígonos [(x, y), ...].
ZONAS_DESCANSO = []
# D5 · Si se levanta sola: segundos de pie (o sentada fuera del suelo) para volver a NORMAL
T_RECUPERADO = 3.0
# D6 · Si desaparece justo después de bajar: segundos sin verla antes de avisar
T_OCLUSION = 30.0
T_TOLERANCIA_PERDIDA = 0.5  # huecos más cortos del modelo se ignoran
# D7 · Si sale andando por un borde de la imagen, no es caída
MARGEN_BORDE = 0.08
# D8 · Confianza mínima para usar un punto
CONF_KP_MIN = 0.3
# Referencia de "altura de pie"
ANG_DE_PIE = 30.0
RATIO_DE_PIE = 0.8
ALTURA_DE_PIE = 0.75
VENTANA_REF = 10.0          # s de memoria de la altura de pie
# D10 · Modo varias personas (opcional; por defecto se sigue a una sola persona)
MIN_TAM_PERSONA = 0.15      # lado mayor de la caja / lado del fotograma: lo más pequeño suele ser tele, póster o reflejo.
                            # Lado mayor y no alto: una persona tumbada tiene la caja baja pero larga.
MIN_CONF_PERSONA = 0.5      # confianza mínima de la detección para seguirla
T_ESTABLE = 1.0             # s viéndola antes de aplicarle reglas (descarta detecciones fugaces)
T_OLVIDO = 5.0              # s sin verla, estando NORMAL, para olvidarla

NORMAL, DUDA, CAIDA = 'NORMAL', 'DUDA', 'CAIDA'


@dataclass
class Medidas:
    """Lo que las reglas miden de la persona en un fotograma."""
    angulo: float | None      # tronco respecto a la vertical (0 = de pie, 90 = tumbado)
    ratio: float              # ancho / alto de la caja
    alto: float               # alto de la caja en píxeles
    hombros_y: float | None   # y media de los hombros (píxeles, crece hacia abajo)
    cadera: tuple | None      # (x, y) media de las caderas, normalizada 0-1
    centro: tuple             # centro de la caja, normalizado 0-1


@dataclass
class Decision:
    estado: str
    motivo: str
    postura: str = 'sin_persona'
    segundos: float = 0.0     # tiempo en el suelo / sin verse desde que empezó la duda
    velocidad: float = 0.0    # bajada de hombros (alturas/s)
    alto_rel: float | None = None
    evento: str | None = None  # 'AVISO', 'CAIDA_RECUPERADA', 'LEVANTADA_TRAS_AVISO'
    en_suelo: bool = False
    medidas: Medidas | None = field(default=None, repr=False)


def _punto_medio(puntos, i, j):
    """Media de dos puntos fiables; si solo uno es fiable, ese; si ninguno, None."""
    validos = [puntos[k][:2] for k in (i, j) if puntos[k][2] >= CONF_KP_MIN]
    if not validos:
        return None
    return (sum(p[0] for p in validos) / len(validos), sum(p[1] for p in validos) / len(validos))


def _dentro(punto, poligono):
    """Ray casting: ¿está el punto dentro del polígono?"""
    x, y = punto
    dentro = False
    for (x1, y1), (x2, y2) in zip(poligono, poligono[1:] + poligono[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            dentro = not dentro
    return dentro


def medir(puntos, caja, ancho, alto):
    """puntos: 17 x (x, y, conf) en píxeles. caja: (x1, y1, x2, y2) en píxeles."""
    x1, y1, x2, y2 = caja
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    hombros = _punto_medio(puntos, HOMBRO_IZQ, HOMBRO_DER)
    cadera = _punto_medio(puntos, CADERA_IZQ, CADERA_DER)
    angulo = None
    if hombros and cadera:
        dx, dy = hombros[0] - cadera[0], hombros[1] - cadera[1]
        angulo = math.degrees(math.atan2(abs(dx), abs(dy)))
    return Medidas(angulo=angulo, ratio=w / h, alto=h,
                   hombros_y=hombros[1] if hombros else None,
                   cadera=(cadera[0] / ancho, cadera[1] / alto) if cadera else None,
                   centro=((x1 + x2) / 2 / ancho, (y1 + y2) / 2 / alto))


class DetectorCaidas:
    """Máquina de estados NORMAL / DUDA / CAIDA para una persona."""

    def __init__(self, t_suelo_aviso=T_SUELO_AVISO, zonas_descanso=None):
        self.t_suelo_aviso = t_suelo_aviso
        self.zonas = ZONAS_DESCANSO if zonas_descanso is None else zonas_descanso
        self.estado = NORMAL
        self.motivo = 'sin datos'
        self.inicio_duda = None          # cuándo empezó lo que se está contando
        self.inicio_suelo = None         # cuándo empezó la racha actual "en el suelo"
        self.inicio_fuera_suelo = None   # cuándo empezó la racha actual "fuera del suelo"
        self.entro_por_bajada = False
        self.alturas_de_pie = deque()    # (t, alto) cuando está claramente de pie
        self.alturas = deque()           # (t, alto) siempre: reserva si aún no la ha visto de pie
        self.hombros = deque()           # (t, hombros_y)
        self.ultima_vista = None         # (t, Medidas, postura)

    # --- medidas auxiliares -------------------------------------------------
    def _altura_ref(self, t, m):
        if m.angulo is not None and m.angulo <= ANG_DE_PIE and m.ratio <= RATIO_DE_PIE:
            self.alturas_de_pie.append((t, m.alto))
        self.alturas.append((t, m.alto))
        for cola in (self.alturas_de_pie, self.alturas):
            while cola and t - cola[0][0] > VENTANA_REF:
                cola.popleft()
        # Si no la ha visto de pie, usa la mayor altura reciente (peor estimación, pero algo).
        return max((a for _, a in (self.alturas_de_pie or self.alturas)), default=None)

    def _velocidad(self, t, m, h_ref):
        """Velocidad de bajada de los hombros en alturas de persona por segundo."""
        if m.hombros_y is None or h_ref is None:
            return 0.0
        self.hombros.append((t, m.hombros_y))
        while len(self.hombros) > 1 and t - self.hombros[1][0] >= VENTANA_VEL:
            self.hombros.popleft()
        t0, y0 = self.hombros[0]
        if t - t0 < VENTANA_VEL * 0.5:
            return 0.0
        return (m.hombros_y - y0) / h_ref / (t - t0)

    def _postura(self, m, alto_rel):
        if (m.angulo is not None and m.angulo >= ANG_TUMBADO) or m.ratio >= RATIO_TUMBADO:
            return 'tumbado'
        if alto_rel is not None and alto_rel < ALTURA_BAJA:
            return 'bajo'
        if (m.angulo is None or m.angulo <= ANG_DE_PIE) and (alto_rel is None or alto_rel >= ALTURA_DE_PIE):
            return 'de_pie'
        return 'intermedio'

    def _en_zona_descanso(self, m):
        punto = m.cadera or m.centro
        return any(_dentro(punto, z) for z in self.zonas)

    def _cerca_del_borde(self, m):
        x, y = m.centro
        return x < MARGEN_BORDE or x > 1 - MARGEN_BORDE or y > 1 - MARGEN_BORDE

    # --- transición -----------------------------------------------------------
    def _pasar(self, estado, motivo, t_inicio=None, por_bajada=False):
        self.estado, self.motivo = estado, motivo
        if estado == DUDA and t_inicio is not None:
            self.inicio_duda = t_inicio
            self.entro_por_bajada = por_bajada
            self.inicio_fuera_suelo = None   # "levantada" se cuenta desde ahora, no desde antes de caer
        if estado == NORMAL:
            self.inicio_duda = None
            self.entro_por_bajada = False

    def actualizar(self, t, puntos=None, caja=None, ancho=1, alto=1):
        """Procesa un fotograma. puntos/caja = None si el modelo no ve a nadie."""
        if puntos is None or caja is None:
            return self._sin_persona(t)

        m = medir(puntos, caja, ancho, alto)
        h_ref = self._altura_ref(t, m)
        alto_rel = m.alto / h_ref if h_ref else None
        v = self._velocidad(t, m, h_ref)
        postura = self._postura(m, alto_rel)
        en_zona = self._en_zona_descanso(m)
        en_suelo = postura in ('tumbado', 'bajo') and not en_zona
        self.ultima_vista = (t, m, postura)

        if en_suelo:
            self.inicio_suelo = self.inicio_suelo if self.inicio_suelo is not None else t
            self.inicio_fuera_suelo = None
        else:
            self.inicio_fuera_suelo = self.inicio_fuera_suelo if self.inicio_fuera_suelo is not None else t
            self.inicio_suelo = None

        evento = None
        if self.estado == NORMAL:
            # Dejarse caer en la cama o el sofá es rápido pero no es caída.
            if v >= V_CAIDA_MIN and postura != 'de_pie' and not en_zona:
                self._pasar(DUDA, f'bajada brusca ({v:.2f} alturas/s)', t, por_bajada=True)
            elif en_suelo and t - self.inicio_suelo >= T_CONFIRMA_SUELO:
                self._pasar(DUDA, f'{postura} fuera de cama/sofá: posible caída lenta', self.inicio_suelo)
            elif en_suelo:
                self.motivo = f'{postura}: comprobando ({t - self.inicio_suelo:.1f} s)'
            elif postura in ('tumbado', 'bajo'):
                self.motivo = f'{postura} en cama/sofá'
            else:
                self.motivo = postura

        elif self.estado in (DUDA, CAIDA):
            levantada = self.inicio_fuera_suelo is not None and t - self.inicio_fuera_suelo >= T_RECUPERADO
            if levantada:
                if self.estado == CAIDA:
                    evento = 'LEVANTADA_TRAS_AVISO'
                elif self.entro_por_bajada:
                    evento = 'CAIDA_RECUPERADA'
                self._pasar(NORMAL, 'se ha levantado')
            elif self.estado == DUDA:
                if en_suelo:
                    self.motivo = f'{postura} en el suelo'
                if t - self.inicio_duda >= self.t_suelo_aviso:
                    self._pasar(CAIDA, f'{t - self.inicio_duda:.0f} s en el suelo sin levantarse')
                    evento = 'AVISO'

        return Decision(self.estado, self.motivo, postura,
                        segundos=(t - self.inicio_duda) if self.inicio_duda is not None else 0.0,
                        velocidad=v, alto_rel=alto_rel, evento=evento, medidas=m, en_suelo=en_suelo)

    def _sin_persona(self, t):
        evento = None
        if self.ultima_vista is None:
            return Decision(self.estado, 'sin persona')
        t_vista, m, postura = self.ultima_vista
        perdida = t - t_vista
        if perdida < T_TOLERANCIA_PERDIDA:
            # Hueco corto del modelo: se mantiene la decisión anterior.
            return Decision(self.estado, self.motivo, postura,
                            segundos=(t - self.inicio_duda) if self.inicio_duda is not None else 0.0)
        self.inicio_fuera_suelo = None
        if self.estado == NORMAL:
            if postura in ('tumbado', 'bajo') and not self._en_zona_descanso(m):
                self._pasar(DUDA, 'desaparece estando en el suelo (¿tapada por un mueble?)', t_vista)
            elif postura == 'de_pie' and self._cerca_del_borde(m):
                self.motivo = 'ha salido de la imagen'
            else:
                self.motivo = 'sin persona'
        elif self.estado == DUDA:
            if postura == 'de_pie' and self._cerca_del_borde(m):
                self._pasar(NORMAL, 'ha salido de la imagen andando')
            else:
                self.motivo = f'no se la ve desde hace {perdida:.0f} s tras bajar'
                if t - self.inicio_duda >= min(self.t_suelo_aviso, T_OCLUSION):
                    self._pasar(CAIDA, f'{t - self.inicio_duda:.0f} s sin verla tras bajar')
                    evento = 'AVISO'
        return Decision(self.estado, self.motivo, 'sin_persona',
                        segundos=(t - self.inicio_duda) if self.inicio_duda is not None else 0.0,
                        evento=evento)


def elegir_persona(detecciones):
    """De varias detecciones (caja, puntos, conf), se queda con la de caja más grande."""
    if not detecciones:
        return None
    return max(detecciones, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))


class SeguidorPersonas:
    """Modo varias personas: un DetectorCaidas por cada número de seguimiento (ByteTrack).

    Inconvenientes (por eso no es el modo por defecto):
      - Si dos personas se cruzan o una queda tapada, el seguimiento puede cambiarles el
        número. Para las reglas, la anterior "desaparece" y, si estaba en el suelo o bajando,
        entra en DUDA y puede acabar en aviso: más falsas alarmas.
      - Personas en la tele, pósteres o reflejos tendrían sus propias reglas
        (se filtran con MIN_TAM_PERSONA, MIN_CONF_PERSONA y T_ESTABLE, pero no siempre).
    """

    def __init__(self, t_suelo_aviso=T_SUELO_AVISO, zonas_descanso=None):
        self.t_suelo_aviso = t_suelo_aviso
        self.zonas = zonas_descanso
        self.personas = {}   # id -> {'detector', 'primera', 'ultima', 'decision', 'caja', 'puntos'}

    def actualizar(self, t, detecciones, ancho, alto):
        """detecciones: [(id, caja, puntos, conf)]. Devuelve {id: persona} con su última Decision
        (decision = None mientras no lleve T_ESTABLE s, todavía sin reglas)."""
        vistas = set()
        for pid, caja, puntos, conf in detecciones:
            tam = max((caja[2] - caja[0]) / ancho, (caja[3] - caja[1]) / alto)
            if pid is None or conf < MIN_CONF_PERSONA or tam < MIN_TAM_PERSONA:
                continue
            vistas.add(pid)
            p = self.personas.setdefault(pid, dict(
                detector=DetectorCaidas(self.t_suelo_aviso, self.zonas), primera=t, decision=None))
            p.update(ultima=t, caja=caja, puntos=puntos)
            if t - p['primera'] >= T_ESTABLE:
                p['decision'] = p['detector'].actualizar(t, puntos, caja, ancho, alto)

        for pid, p in list(self.personas.items()):
            if pid in vistas:
                continue
            p['caja'] = p['puntos'] = None
            if p['decision'] is None:            # nunca llegó a ser estable: se descarta
                if t - p['ultima'] > T_ESTABLE:
                    del self.personas[pid]
                continue
            p['decision'] = p['detector'].actualizar(t)   # sin verla: misma lógica que con una persona
            if p['detector'].estado == NORMAL and t - p['ultima'] > T_OLVIDO:
                del self.personas[pid]
        return self.personas
