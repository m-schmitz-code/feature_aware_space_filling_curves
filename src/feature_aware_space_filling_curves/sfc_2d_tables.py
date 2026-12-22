"""Lookup tables of FeatureAwareSFC2D: pixel order inside each 2x2 block."""

# Defines order for all possible not excursion block
# As key the four directions (up, right, down, left) with the keys i (in), o (out), e (excurion) and x (not used)
# As value the order of the pixels in the block, 0 = top-left, 1 = top-right, 2 = bottom-left, 3 = bottom-right

linearization_regular = {
    "oixx": [1,3,2,0],
    "oxix": [2,3,1,0],
    "oxxi": [2,3,1,0],
    "ioxx": [0,2,3,1],
    "ixox": [1,0,2,3],
    "ixxo": [0,1,3,2],
    "xoix": [2,0,1,3],
    "xoxi": [2,0,1,3],
    "xiox": [3,1,0,2],
    "xixo": [3,1,0,2],
    "xxoi": [0,1,3,2],
    "xxio": [2,3,1,0],

    "oxxx": [2,3,1,0],
    "xoxx": [0,2,3,1],
    "xxox": [0,1,3,2],
    "xxxo": [1,3,2,0],
    "ixxx": [0,1,3,2],
    "xixx": [1,3,2,0],
    "xxix": [2,3,1,0],
    "xxxi": [0,2,3,1],
}

linearization_crossing = {
    "oiex": [1,3,2,0],
    "oixe": [1,3,2,0],
    "oeix": [2,3,1,0],
    "oxie": [3,2,0,1],
    "oexi": [2,3,1,0],
    "oxei": [2,3,1,0],

    "ioex": [0,2,3,1],
    "ioxe": [0,2,3,1],
    "ieox": [0,1,3,2],
    "ixoe": [1,0,2,3],
    "iexo": [0,1,3,2],
    "ixeo": [0,1,3,2],

    "eoix": [2,0,1,3],
    "xoie": [2,0,1,3],
    "eoxi": [2,0,1,3],
    "xoei": [0,2,3,1],

    "eiox": [3,1,0,2],
    "xioe": [3,1,0,2],
    "eixo": [3,1,0,2],
    "xieo": [1,3,2,0],

    "exoi": [0,1,3,2],
    "xeoi": [0,1,3,2],

    "exio": [2,3,1,0],
    "xeio": [2,3,1,0],


    "oiee": [1,3,2,0],
    "oeie": [2,0,3,1],
    "oeei": [2,3,1,0],
    "ioee": [0,2,3,1],
    "ieoe": [1,3,0,2],
    "ieeo": [0,1,3,2],

    "eoie": [3,2,0,1],
    "eoei": [0,1,2,3],
    "eioe": [1,0,2,3],
    "eieo": [3,2,1,0],

    "eeoi": [0,1,3,2],
    "eeio": [2,3,1,0],


}


crossing_excursion_insert_positions = {
    "oiex": [2],
    "oixe": [3],
    "oeix": [2],
    "oxie": [2],
    "oexi": [2],
    "oxei": [1],

    "ioex": [2],
    "ioxe": [1],
    "ieox": [2],
    "ixoe": [2],
    "iexo": [2],
    "ixeo": [3],

    "eoix": [2],
    "xoie": [1],
    "eoxi": [2],
    "xoei": [2],

    "eiox": [2],
    "xioe": [3],
    "eixo": [2],
    "xieo": [2],

    "exoi": [1],
    "xeoi": [2],

    "exio": [3],
    "xeio": [2],

    "oiee": [2,3],
    "oeie": [1,3],
    "oeei": [1,2],
    "ioee": [1,2],
    "ieoe": [1,3],
    "ieeo": [2,3],

    "eoie": [2,3],
    "eoei": [1,3],
    "eioe": [1,2],
    "eieo": [1,3],
    "eeoi": [1,2],
    "eeio": [2,3],
}
