"""Late, third study. One pressure digit per landmark, from lift (0) to full (9)."""

from itertools import pairwise
from math import ceil, dist
from pathlib import Path
from random import Random

from PIL import Image

from .figure import smooth
from .late import compare, points, study
from .mypaint import render
from .replay import Recording
from .stroke import Sample, Stroke


def loose(seed=73):
    rng = Random(seed)
    strokes = []

    def line(pressure, data):
        coords = points(data)
        if len(pressure) != len(coords):
            raise ValueError(data)
        steps = max(6, ceil(max(dist(a, b) for a, b in pairwise(coords)) / 3))
        samples = []
        last = coords[0]
        time = 0.0
        for i, q in enumerate(smooth(coords, False, steps)):
            j = min(i // steps, len(coords) - 2)
            t = i / steps - j
            w = (int(pressure[j]) * (1 - t) + int(pressure[j + 1]) * t) / 9
            w = w**0.63
            time += max(0.0005, dist(q, last) * (0.0022 + 0.002 * w * w))
            last = q
            x, y = q
            samples.append(
                Sample(
                    round(2 * x + rng.uniform(-0.45, 0.45), 2),
                    round(2 * y + rng.uniform(-0.45, 0.45), 2),
                    round(w, 4),
                    round(time, 6),
                )
            )
        strokes.append(Stroke(tuple(samples)))

    # Face and fall of the hair.
    line("156840", "365 221 364 248 360 264 360 270 373 272 378 278")
    line("4625860", "374 279 385 278 390 284 398 293 411 300 428 289 444 270")
    line("19940", "372 253 377 255 383 255 389 253 398 246")
    line("031", "364 247 377 239 391 238")
    line("0620", "431 285 442 297 461 329 468 358")
    line("0169510", "344 251 343 206 361 169 407 144 463 150 495 176 514 220")
    line("159620", "413 141 383 165 364 205 359 243 368 296 399 340")
    line("049830", "381 160 393 205 441 232 476 288 479 373 432 452")
    line("0379530", "470 148 502 181 512 229 516 279 535 313 572 333 609 365")
    line("258540", "401 158 463 195 491 255 502 311 493 352 457 405")
    line("05520", "388 193 406 249 404 310 427 364 433 410")
    line("07840", "442 252 453 301 479 346 482 388 444 461")
    line("098310", "387 153 406 194 459 229 501 301 547 324 635 319")
    line("052410", "373 186 353 227 351 277 375 323 419 367 422 401")
    line("0799950", "415 196 456 236 476 282 487 339 475 381 461 407 413 441")
    # Shoulder, sleeves and the grip.
    line("025430", "446 316 425 346 415 403 401 440 415 450 450 458")
    line("0420", "439 380 450 426 470 466 472 481")
    line("057741", "500 349 539 332 573 351 593 395 601 447 611 470")
    line("01640", "519 382 525 420 542 463 565 470 610 462")
    line("15370", "411 451 398 488 394 513 404 525 429 528")
    line("04250", "414 496 443 483 491 476 542 454 568 451")
    line("0630", "541 481 509 493 475 503 449 504")
    line("1560", "536 464 553 455 571 456 578 465")
    line("0479841", "602 464 605 509 601 540 589 551 544 554 486 541 435 524")
    line("0540", "549 475 553 506 557 517 572 523")
    line("0465831", "563 518 497 514 452 505 425 488 407 498 411 517 443 528")
    line("1520", "417 519 419 504 428 498 442 502")
    line("0630", "427 509 436 491 451 502 464 508")
    line("0720", "534 462 548 447 569 445 580 453")
    # Waist and hem.
    line("15730", "485 542 490 562 519 575 569 577 614 566")
    line("025820", "495 560 473 601 445 665 424 743 390 829 376 847")
    line("036820", "595 545 624 604 645 669 654 758 673 830 692 846")
    line("16950", "525 582 509 651 465 784 432 837 460 770")
    line("01480", "571 605 560 723 572 796 596 847 617 849")
    line("047310", "373 821 411 838 468 835 511 850 546 848 577 830")
    line("16520", "560 840 600 853 630 839 656 839 683 832")
    line("09510", "611 589 636 650 648 733 657 814 690 850")
    line("1730", "482 585 435 695 403 805 356 860")
    # Knees and shoes.
    line("0234510", "414 847 412 928 406 971 420 1010 442 1151 447 1230 436 1267")
    line("0524720", "478 840 454 974 465 1019 478 1083 471 1196 472 1251 477 1278")
    line("0420", "424 956 429 980 442 990 448 1004")
    line("0368620", "526 841 501 951 500 981 522 1018 554 1111 587 1210 592 1254")
    line(
        "26406830",
        "607 851 567 932 553 977 576 1024 598 1080 602 1146 615 1240 624 1273",
    )
    line("1520", "510 958 519 981 533 986 542 987")
    line("0578860", "446 1235 432 1271 376 1297 374 1313 417 1316 483 1313 472 1255")
    line("0270", "395 1304 421 1292 465 1286 479 1301")
    line("0478920", "588 1231 579 1269 526 1294 518 1311 558 1317 633 1313 617 1256")
    line("0630", "544 1306 588 1287 614 1287 624 1302")
    line("0530", "349 1320 426 1319 588 1321 709 1316")
    return Recording((2000, 2920), tuple(strokes), 19, seed)


def main():
    out = Path("output/late-free")
    out.mkdir(parents=True, exist_ok=True)
    old = Path("output/late/study.png")
    original = Image.open(old).convert("RGB") if old.exists() else render(study())
    path = out / "study.json"
    loose().save(path)
    new = render(Recording.load(path))
    new.save(out / "study.png")
    compare(out, original, new, ("精修", "写意"))


if __name__ == "__main__":
    main()
