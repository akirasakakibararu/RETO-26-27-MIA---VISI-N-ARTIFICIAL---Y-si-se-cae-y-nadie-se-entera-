# Definición de caída

> Documento de referencia para las reglas del sistema. Cada valor de la tabla de decisiones (sección 5) tiene una constante con el mismo nombre en el código. Si se cambia aquí, se cambia allí, y viceversa, en el mismo commit.

**Versión:** 0.1 · **Fecha:** ___ · **Autores:** ___ y ___

---

## 1. Definición

<!-- Una o dos frases. Debe poder leerse en voz alta en la defensa sin mirar nada más. -->

> Una caída es ___

**Cuándo avisa el sistema:** ___

---

## 2. Cliente

<!-- Para quién está pensado y qué cambia eso en el sistema. -->

- **Quién encarga:** empresa de teleasistencia.
- **Para quién:** personas mayores (70–95 años) que viven solas. Mujeres y hombres; algunas con bastón o andador, algunas ven poco, se levantan de noche.
- **Quién recibe el aviso:** un familiar o la persona de guardia de teleasistencia, que llama y decide. **El sistema nunca llama al 112.**
- **Caso de referencia:** Miren, 84 años, camina despacio con bastón, se levanta de noche al baño, su hija vive a 60 km.

**Qué implica para el diseño** (completar):

| Característica del cliente | Consecuencia en el sistema |
|---|---|
| Se mueve y reacciona más despacio | ___ |
| A menudo no puede levantarse sola | ___ |
| Usa bastón o andador | ___ |
| Se levanta de noche (poca luz) | ___ |
| Lo más dañino es el tiempo en el suelo | ___ |

---

## 3. Qué SÍ es caída

| Tipo | Cómo es | Qué la delata en los 17 puntos | Regla que la detecta |
|---|---|---|---|
| **Tropezón / resbalón** | Rápida; hacia delante, atrás o de lado | ___ | `___` |
| **Desmayo** | Se desploma en vertical, doblándose | ___ | `___` |
| **Caída lenta** | Se escurre de la silla o la cama al suelo, sin velocidad | ___ | `___` |

**Después de caer:** <!-- ¿Se queda quieta (desmayo) o se mueve sin conseguir levantarse? ¿Cómo lo trata el sistema? -->
___

---

## 4. Qué NO es caída (pero se le parece)

| Situación | Por qué se parece | Qué la distingue | Cómo la descarta el sistema |
|---|---|---|---|
| Se sienta despacio en el sofá | Baja la cadera | ___ | ___ |
| Se tumba en la cama a propósito | Cuerpo horizontal | ___ | ___ |
| Se agacha a recoger algo y se levanta | Baja la cabeza | ___ | ___ |
| Se arrodilla a buscar bajo la cama | Cerca del suelo | ___ | ___ |
| Se sienta en el suelo a propósito | Termina en el suelo | ___ | ___ |
| Duerme en el sillón con la cabeza caída | Postura flexionada, inmóvil | ___ | ___ |
| Sale de la imagen con el andador | Desaparece la persona | ___ | ___ |
| Entra de noche con poca luz | Puntos con baja confianza | ___ | ___ |

---

## 5. Decisiones de frontera

<!-- El nombre de la columna "Constante" debe existir tal cual en el código. -->

> Valores **provisionales**, puestos al escribir las reglas en `scripts/reglas_caida.py`. Ajustar solo con vídeos de train/validación (norma 4) y completar «Fuente».

| # | Decisión | Valor | Por qué (pensando en el cliente) | Fuente | Constante |
|---|---|---|---|---|---|
| D1 | Segundos en el suelo antes de avisar | 30 s | Da tiempo a que intente levantarse (reacciona más despacio), pero no la deja mucho en el suelo | ___ | `T_SUELO_AVISO` |
| D2 | Velocidad mínima de bajada de los hombros para "bajada brusca" | 0,8 alturas/s (medida en 0,5 s) | Sentarse despacio queda muy por debajo; tropezón y desmayo, por encima | ___ | `V_CAIDA_MIN`, `VENTANA_VEL` |
| D3 | Cómo se decide "está en el suelo" | Tronco ≥ 60° de la vertical **o** caja ancho/alto ≥ 1,2 (tumbado), **o** altura < 55 % de su altura de pie (encogido) | Cubre tumbada de lado, boca arriba y encogida tras un desmayo o una caída lenta | ___ | `ANG_TUMBADO`, `RATIO_TUMBADO`, `ALTURA_BAJA` |
| D3b | Tiempo en el suelo para entrar en DUDA sin bajada brusca | 1 s | Caída lenta (se escurre de la silla): no hay velocidad, solo postura. La DUDA no avisa, así que puede ser sensible | ___ | `T_CONFIRMA_SUELO` |
| D4 | Cama vs. suelo | Zonas de cama y sofá marcadas por el instalador; tumbada dentro de una zona = normal. Dejarse caer en ellas tampoco cuenta como bajada brusca | Con solo 17 puntos son casi iguales; la cámara es fija, así que la cama no se mueve | Enunciado, pregunta C | `ZONAS_DESCANSO` |
| D5 | Si se cae y se levanta sola | No avisa; registra `CAIDA_RECUPERADA`. Cuenta como levantada tras 3 s seguidos fuera del suelo | Si puede levantarse no hace falta llamar, pero conviene que la familia lo sepa | ___ | `T_RECUPERADO` |
| D6 | Si desaparece estando en el suelo o tras bajar | Sigue en DUDA y cuenta el tiempo; avisa a los 30 s sin verla | Puede estar tapada por la cama o un mueble: «no la veo» no es «todo bien» | Enunciado, pregunta B | `T_OCLUSION` |
| D6b | Huecos cortos del modelo | < 0,5 s se ignoran | El modelo a veces pierde a la persona un fotograma | ___ | `T_TOLERANCIA_PERDIDA` |
| D7 | Si sale andando por un borde de la imagen | No es caída: «ha salido de la imagen» | Se fue de pie por la puerta | ___ | `MARGEN_BORDE` |
| D8 | Confianza mínima de un punto para usarlo | 0,3 | Por debajo, el punto suele estar inventado (de noche, tapado) | ___ | `CONF_KP_MIN` |
| D9 | Qué hace si no ve a nadie | Si antes estaba de pie y normal: nada («sin persona»). Si estaba en el suelo o en duda: ver D6 | ___ | ___ | — |
| D10 | Varias personas en la imagen | **Modo una persona (por defecto):** se sigue a la de caja más grande. **Modo varias (opcional, tecla M):** reglas por persona; solo se siguen detecciones con lado mayor ≥ 15 % del fotograma, confianza ≥ 0,5 y vistas ≥ 1 s; se olvidan tras 5 s sin verlas estando en NORMAL | Vive sola; el modo varias da más falsas alarmas si se cruzan o se tapan, o por la tele y los reflejos | ___ | `elegir_persona()`, `SeguidorPersonas`, `MIN_TAM_PERSONA`, `MIN_CONF_PERSONA`, `T_ESTABLE`, `T_OLVIDO` |
| D11 | Si cae una persona y hay otra presente (modo varias) | Se avisa igual; el aviso indica cuántas personas más hay | ___ (decidir: ¿avisar igual o con menor prioridad, si hay alguien que puede ayudar?) | ___ | `enviar_aviso()` |

### Zona de duda

<!-- Casos que no son claramente caída ni claramente normales. -->

- **Cuándo entra en duda:** bajada brusca (D2), o en el suelo fuera de cama/sofá durante 1 s (D3b), o desaparece estando en el suelo (D6).
- **Qué hace el sistema en duda:** no avisa; muestra «posible caída» y cuenta los segundos desde que empezó.
- **Cuándo sale de la duda:** hacia **caída** si sigue en el suelo o sin verse `T_SUELO_AVISO` s; hacia **normal** si está fuera del suelo `T_RECUPERADO` s seguidos o sale de pie por un borde.

### Estados del sistema

```
NORMAL ──(bajada brusca / 1 s en el suelo / desaparece en el suelo)──► DUDA
DUDA   ──(3 s fuera del suelo, o sale de pie por un borde)───────────► NORMAL
DUDA   ──(30 s en el suelo o sin verse)──────────────────────────────► CAÍDA ──► AVISO a una persona
CAÍDA  ──(3 s fuera del suelo)───────────────────────────────────────► NORMAL
```

---

## 6. Limitaciones conocidas

<!-- Qué casos no resolvemos bien y por qué. Mejor decirlo antes de que lo pregunten. -->

- Sin zonas de cama/sofá marcadas, acostarse en la cama se confunde con estar en el suelo.
- Los clips de FallVision duran 2-5 s: no sirven para comprobar el aviso a los 30 s, solo la entrada en DUDA.
- Si al empezar no se ve a la persona de pie, la «altura de pie» se estima peor y la velocidad pierde fiabilidad.
- Agacharse o arrodillarse más de 1 s entra en DUDA (sin avisar); solo avisaría si dura 30 s.
- ___

---

## 7. Fuentes y uso de IA

### Fuentes fiables

| Afirmación que usamos | Fuente |
|---|---|
| ___ | ___ |
| ___ | ___ |

### Uso de IA

| Para qué | Herramienta | Rol pedido | Prompt (resumen) | Contrastado con |
|---|---|---|---|---|
| ___ | ___ | Geriatra / enfermera | ___ | ___ |
| ___ | ___ | Técnico de teleasistencia | ___ | ___ |
| ___ | ___ | Especialista en biomecánica | ___ | ___ |
| ___ | ___ | Hija de Miren / Miren | ___ | ___ |
