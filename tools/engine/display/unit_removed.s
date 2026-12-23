# Display: a unit that is taken off the map ends its movement.
#
# The display keeps a list of what each unit still has to walk. An arrival is reported when the walk is over, and the end
# of the turn waits for all reports. To remove a unit the game puts the last unit of the list in its place and then lets go
# of the walks at the end of the list, which are none by then. The walks of the removed unit are lost and with them its
# report: the turn never ends. In the original game a unit has always arrived before it is removed. With catch_up.s it
# may still be on its way. This lets go of its walks first, with the game's own function.
#
# rcx: the removed unit in the list, rdx: the last one

call 4E65B0 4E3970

    push rcx
    push rdx
    sub rsp,0x28
    call {4E8A30}                        # let go of all walks of this unit
    add rsp,0x28
    pop rdx
    pop rcx
    jmp {4E3970}                         # the original function
