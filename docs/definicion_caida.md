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

| # | Decisión | Valor | Por qué (pensando en el cliente) | Fuente | Constante |
|---|---|---|---|---|---|
| D1 | Segundos en el suelo antes de avisar | ___ s | ___ | ___ | `T_SUELO_AVISO` |
| D2 | Velocidad mínima de bajada para "caída rápida" | ___ | ___ | ___ | `V_CAIDA_MIN` |
| D3 | Cómo se decide "está en el suelo" | ___ | ___ | ___ | `___` |
| D4 | Cama vs. suelo | ___ | ___ | ___ | `___` |
| D5 | Si se cae y se levanta sola en < ___ s | ¿avisa? ___ | ___ | ___ | `T_LEVANTA_SOLA` |
| D6 | Si la persona desaparece justo tras bajar de golpe | ___ | ___ | ___ | `T_OCLUSION` |
| D7 | Si la persona sale andando de la imagen | ___ | ___ | ___ | `___` |
| D8 | Confianza mínima de un punto para usarlo | ___ | ___ | ___ | `CONF_KP_MIN` |
| D9 | Qué hace el sistema si no ve a nadie | ___ | ___ | ___ | `___` |

### Zona de duda

<!-- Casos que no son claramente caída ni claramente normales. -->

- **Cuándo entra en duda:** ___
- **Qué hace el sistema en duda:** ___ (p. ej. espera más, muestra «posible caída», aviso de menor prioridad)
- **Cuándo sale de la duda:** hacia **caída** si ___; hacia **normal** si ___.

### Estados del sistema

```
NORMAL ──(___)──► DUDA ──(___)──► CAÍDA ──► AVISO a una persona
   ▲                 │
   └─────(___)───────┘
```

---

## 6. Limitaciones conocidas

<!-- Qué casos no resolvemos bien y por qué. Mejor decirlo antes de que lo pregunten. -->

- ___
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
